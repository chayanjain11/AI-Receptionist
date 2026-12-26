"""WebSocket relay between browser and Google Gemini Live API.

Voice pipeline: Browser ↔ FastAPI (/ws/voice) ↔ Gemini Live (gemini-live-1).
The server intercepts events for prompt swapping, call logging, and type detection.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import ssl
import time
from dataclasses import dataclass, field
from urllib.parse import quote

import websockets
from fastapi import WebSocket, WebSocketDisconnect

from backend.dashboard_broadcaster import broadcaster
from backend.models import Contact, ConversationTurn, OwnerProfile
from backend.prompts import (
    bypass_prompt,
    get_onboarding_prompt,
    get_prompt,
    get_tools_for_call,
    get_tools_for_onboarding,
    map_caller_type_to_prompt_key,
    personal_prompt,
)
from backend.screening import screen_call
from backend.storage import storage

logger = logging.getLogger(__name__)

GEMINI_LIVE_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
GEMINI_LIVE_MODEL = "gemini-live-1"
# Browser captures 24kHz mono PCM16; Gemini resamples if needed and always outputs 24kHz.
INPUT_AUDIO_MIME_TYPE = "audio/pcm;rate=24000"
# 100ms of silence, sent occasionally so long calls don't hit the 120s inactivity timeout.
_SILENCE_CHUNK_B64 = base64.b64encode(b"\x00" * (2400 * 2)).decode("ascii")
_KEEPALIVE_INTERVAL_S = 90


def _get_api_key() -> str:
    return os.environ.get("GEMINI_API_KEY", "").strip()


def _gemini_ws_url(api_key: str) -> str:
    return f"{GEMINI_LIVE_URL}?key={quote(api_key, safe='')}"


def _build_ssl_context() -> ssl.SSLContext:
    """Build an SSL context with a working CA bundle.

    macOS python.org installs often lack the default CA file, which causes
    `CERTIFICATE_VERIFY_FAILED` when connecting to the Gemini Live API.
    """
    try:
        import certifi  # type: ignore

        return ssl.create_default_context(cafile=certifi.where())
    except Exception:
        pass

    for cafile in (
        "/etc/ssl/cert.pem",
        "/opt/homebrew/etc/openssl@3/cert.pem",
        "/usr/local/etc/openssl/cert.pem",
    ):
        if os.path.exists(cafile):
            return ssl.create_default_context(cafile=cafile)

    return ssl.create_default_context()


def _sanitize_schema(schema: dict) -> dict:
    """Strip JSON Schema keys unsupported by Gemini's FunctionDeclaration Schema.

    Gemini objects accept arbitrary properties by default, so OpenAPI's
    ``additionalProperties`` is both unnecessary and rejected with 1007.
    """
    cleaned = {k: v for k, v in schema.items() if k != "additionalProperties"}
    if isinstance(cleaned.get("properties"), dict):
        cleaned["properties"] = {
            key: _sanitize_schema(value) if isinstance(value, dict) else value
            for key, value in cleaned["properties"].items()
        }
    if isinstance(cleaned.get("items"), dict):
        cleaned["items"] = _sanitize_schema(cleaned["items"])
    return cleaned


def _gemini_tools(tools: list[dict]) -> list[dict]:
    """Convert OpenAI-style function definitions to Gemini functionDeclarations."""
    declarations = []
    for tool in tools:
        decl = {k: v for k, v in tool.items() if k != "type"}
        if isinstance(decl.get("parameters"), dict):
            decl["parameters"] = _sanitize_schema(decl["parameters"])
        # Blocking keeps turn-taking close to the original Realtime flow: the
        # model pauses until our backend sends the tool response.
        decl["behavior"] = "BLOCKING"
        declarations.append(decl)
    return declarations


def _setup_message(prompt: str, tools: list[dict]) -> dict:
    declarations = _gemini_tools(tools)
    setup: dict = {
        "model": f"models/{GEMINI_LIVE_MODEL}",
        "generationConfig": {"responseModalities": ["AUDIO"]},
        "inputAudioTranscription": {},
        "outputAudioTranscription": {},
        "systemInstruction": {"parts": [{"text": prompt}]},
        "realtimeInputConfig": {
            "automaticActivityDetection": {
                "prefixPaddingMs": 300,
                "silenceDurationMs": 800,
            }
        },
        "contextWindowCompression": {"slidingWindow": {}},
    }
    if declarations:
        setup["tools"] = {"functionDeclarations": declarations}
    return {"setup": setup}


@dataclass
class CallState:
    """Mutable state for an active call."""

    phone_number: str = ""
    mode: str = "call"  # "call" or "onboarding"
    onboarding_phase: int = 0
    current_prompt_key: str = "greeting"
    is_bypass: bool = False
    is_saved_contact: bool = False
    contact_relationship: str = ""
    contact_priority: str = ""
    caller_type: str = ""
    caller_name: str | None = None
    priority: str = "low"
    language_states: list[str] = field(default_factory=list)
    conversation_history: list[ConversationTurn] = field(default_factory=list)
    ai_transcript_buffer: str = ""
    caller_transcript_buffer: str = ""
    call_id: int | None = None
    is_scammer: bool = False


def _close_error_reason(exc: websockets.ConnectionClosed) -> str:
    code = exc.rcvd.code if exc.rcvd else "unknown"
    reason = (exc.rcvd.reason if exc.rcvd else "") or str(exc)
    return f"Gemini Live closed the connection (code {code}): {reason}"


async def voice_websocket(browser_ws: WebSocket) -> None:
    """Main WebSocket handler for voice connections from the browser."""
    await browser_ws.accept()

    try:
        initial_data = await browser_ws.receive_json()
    except WebSocketDisconnect:
        return

    state = CallState()
    state.mode = initial_data.get("type", "start_call").replace("start_", "")
    state.phone_number = initial_data.get("phone_number", "")
    state.onboarding_phase = initial_data.get("phase", 0)

    owner = storage.owner

    # --- Pre-call screening (call mode only) ---
    if state.mode == "call" and state.phone_number:
        result = screen_call(state.phone_number)
        if result.action == "auto_block":
            await browser_ws.send_json({
                "type": "blocked",
                "reason": result.reason,
            })
            log = storage.add_call_log(
                phone_number=state.phone_number,
                type="scammer",
                priority="low",
                action_taken="auto_blocked",
                timestamp=time.time(),
            )
            await broadcaster.broadcast_new_call(log)
            await browser_ws.close()
            return

        state.current_prompt_key = result.prompt_key
        if result.contact:
            state.caller_name = result.contact.name
            state.priority = result.contact.priority
            state.is_saved_contact = True
            state.contact_relationship = result.contact.relationship or ""
            state.contact_priority = result.contact.priority

        if result.action == "bypass":
            state.is_bypass = True
            await browser_ws.send_json({
                "type": "status",
                "status": "bypass",
                "message": f"High priority contact: {result.contact.name if result.contact else 'unknown'}",
            })

        # Create or resume session
        session = storage.get_or_create_session(state.phone_number)
        if result.session and result.session.history:
            state.conversation_history = list(result.session.history)
            state.caller_type = result.session.caller_type
            state.language_states = list(result.session.language_states)

        # Create call log entry
        log = storage.add_call_log(
            phone_number=state.phone_number,
            caller_name=state.caller_name,
            type=state.caller_type or ("contact" if state.is_bypass else "screening"),
            priority=state.priority,
            action_taken="bypassed" if state.is_bypass else "screening",
            timestamp=time.time(),
            language_states=state.language_states,
        )
        state.call_id = log.call_id
        await broadcaster.broadcast_new_call(log)

    # --- Determine initial prompt and tools ---
    if state.mode == "onboarding":
        prompt = get_onboarding_prompt(state.onboarding_phase, owner)
        tools = get_tools_for_onboarding(state.onboarding_phase)
    elif state.is_bypass and owner:
        prompt = bypass_prompt(owner, state.caller_name or "")
        tools = get_tools_for_call()
    elif state.is_saved_contact and state.current_prompt_key == "personal" and owner:
        prompt = personal_prompt(
            owner,
            contact_name=state.caller_name or "",
            contact_relationship=state.contact_relationship,
            contact_priority=state.contact_priority,
        )
        tools = get_tools_for_call()
    else:
        prompt = get_prompt(state.current_prompt_key, owner)
        tools = get_tools_for_call()

        # For returning callers, prepend conversation context
        if state.conversation_history:
            context = "\n\nPREVIOUS CONVERSATION CONTEXT (this is a returning caller):\n"
            for turn in state.conversation_history[-10:]:
                context += f"{'Caller' if turn.role == 'caller' else 'AI'}: {turn.text}\n"
            prompt = prompt + context

    # --- Connect to Gemini Live API ---
    api_key = _get_api_key()
    if not api_key:
        await browser_ws.send_json({"type": "error", "message": "GEMINI_API_KEY not configured"})
        await browser_ws.close()
        return

    try:
        gemini_ws = await websockets.connect(
            _gemini_ws_url(api_key),
            ssl=_build_ssl_context(),
            max_size=None,
        )
    except Exception as e:
        logger.exception("Failed to connect to Gemini Live: %s", e)
        await browser_ws.send_json({"type": "error", "message": f"Failed to connect to Gemini Live: {e}"})
        await browser_ws.close()
        return

    # --- Send setup and wait for setupComplete ---
    try:
        await gemini_ws.send(json.dumps(_setup_message(prompt, tools)))
        setup_raw = await asyncio.wait_for(gemini_ws.recv(), timeout=20)
        setup_reply = json.loads(setup_raw)
    except asyncio.TimeoutError:
        logger.error("Gemini Live setup timed out")
        await browser_ws.send_json({"type": "error", "message": "Gemini Live setup timed out"})
        await gemini_ws.close()
        await browser_ws.close()
        return
    except websockets.ConnectionClosed as e:
        message = _close_error_reason(e)
        logger.error("Gemini Live closed during setup: %s", message)
        await browser_ws.send_json({"type": "error", "message": message})
        await browser_ws.close()
        return
    except Exception as e:
        logger.exception("Gemini Live setup failed: %s", e)
        await browser_ws.send_json({"type": "error", "message": f"Gemini Live setup failed: {e}"})
        try:
            await gemini_ws.close()
        except Exception:
            pass
        await browser_ws.close()
        return

    if "setupComplete" not in setup_reply:
        detail = setup_reply.get("error") or setup_reply
        logger.error("Gemini Live setup rejected: %s", detail)
        await browser_ws.send_json({"type": "error", "message": f"Gemini Live setup failed: {detail}"})
        try:
            await gemini_ws.close()
        except Exception:
            pass
        await browser_ws.close()
        return

    # Trigger the AI's initial greeting (Gemini speaks first).
    trigger = (
        "[Onboarding session started. Greet the owner warmly and begin Step 1.]"
        if state.mode == "onboarding"
        else "[A phone call has started. Greet the caller warmly now.]"
    )
    try:
        await gemini_ws.send(json.dumps({"realtimeInput": {"text": trigger}}))
    except Exception as e:
        logger.exception("Failed to start Gemini greeting: %s", e)
        await browser_ws.send_json({"type": "error", "message": f"Failed to start voice session: {e}"})
        try:
            await gemini_ws.close()
        except Exception:
            pass
        await browser_ws.close()
        return

    await browser_ws.send_json({"type": "status", "status": "connected"})

    # --- Run bidirectional relay ---
    try:
        await asyncio.gather(
            _relay_browser_to_gemini(browser_ws, gemini_ws, state),
            _relay_gemini_to_browser(browser_ws, gemini_ws, state),
        )
    except WebSocketDisconnect:
        logger.info("Voice session ended: browser disconnected")
    except websockets.ConnectionClosed as e:
        message = _close_error_reason(e)
        logger.exception("Voice session ended: %s", message)
        if e.rcvd and e.rcvd.code not in (1000, 1001):
            try:
                await browser_ws.send_json({"type": "error", "message": message})
            except Exception:
                pass
    except Exception as e:
        logger.exception("Voice session ended with error: %s", e)
        try:
            await browser_ws.send_json({"type": "error", "message": f"Voice session error: {e}"})
        except Exception:
            pass
    finally:
        await _finalize_call(state)
        try:
            await gemini_ws.close()
        except Exception:
            pass


async def _relay_browser_to_gemini(
    browser_ws: WebSocket,
    gemini_ws: websockets.WebSocketClientProtocol,
    state: CallState,
) -> None:
    """Forward audio and UI signals from browser to Gemini Live."""
    while True:
        try:
            data = await asyncio.wait_for(browser_ws.receive_json(), timeout=_KEEPALIVE_INTERVAL_S)
        except asyncio.TimeoutError:
            # Gemini closes idle sessions after 120s (even ping/pong doesn't reset it).
            await gemini_ws.send(json.dumps({
                "realtimeInput": {
                    "audio": {"data": _SILENCE_CHUNK_B64, "mimeType": INPUT_AUDIO_MIME_TYPE}
                }
            }))
            continue

        msg_type = data.get("type", "")

        if msg_type == "audio_data":
            await gemini_ws.send(json.dumps({
                "realtimeInput": {
                    "audio": {"data": data["audio"], "mimeType": INPUT_AUDIO_MIME_TYPE}
                }
            }))

        elif msg_type == "contacts_complete":
            count = data.get("count", 0)
            await gemini_ws.send(json.dumps({
                "realtimeInput": {
                    "text": f"[SYSTEM: The user has finished adding {count} contact(s) through the form. Move on to Step 3 — ask about their delivery instructions and call preferences now.]"
                }
            }))
            logger.info("Contacts complete signal sent to AI (%d contacts)", count)

        elif msg_type == "end_call":
            logger.info("Call ended by user")
            raise WebSocketDisconnect()


async def _flush_transcripts(
    browser_ws: WebSocket,
    state: CallState,
) -> None:
    """Emit accumulated caller/AI transcript chunks as single entries."""
    if state.caller_transcript_buffer.strip():
        text = state.caller_transcript_buffer.strip()
        state.caller_transcript_buffer = ""
        state.conversation_history.append(
            ConversationTurn(role="caller", text=text, timestamp=time.time())
        )
        await browser_ws.send_json({
            "type": "transcript",
            "role": "caller",
            "text": text,
        })

    if state.ai_transcript_buffer.strip():
        text = state.ai_transcript_buffer.strip()
        state.ai_transcript_buffer = ""
        state.conversation_history.append(
            ConversationTurn(role="ai", text=text, timestamp=time.time())
        )
        await browser_ws.send_json({
            "type": "transcript",
            "role": "ai",
            "text": text,
        })


async def _relay_gemini_to_browser(
    browser_ws: WebSocket,
    gemini_ws: websockets.WebSocketClientProtocol,
    state: CallState,
) -> None:
    """Forward audio from Gemini Live to browser, intercepting events for logic."""
    async for raw_message in gemini_ws:
        event = json.loads(raw_message)

        if "error" in event:
            error_msg = event["error"]
            if isinstance(error_msg, dict):
                error_msg = error_msg.get("message", json.dumps(error_msg))
            logger.error("Gemini Live error: %s", error_msg)
            await browser_ws.send_json({"type": "error", "message": str(error_msg)})

        if "goAway" in event:
            logger.warning("Gemini Live GoAway: %s", event["goAway"])

        if "toolCallCancellation" in event:
            logger.info("Gemini canceled tool calls: %s", event["toolCallCancellation"])

        if "toolCall" in event:
            function_calls = event["toolCall"].get("functionCalls", [])
            function_responses = []
            for fc in function_calls:
                name = fc.get("name", "")
                args = fc.get("args") or {}
                call_id = fc.get("id", "")
                try:
                    result_text = await _handle_function_call(
                        browser_ws, gemini_ws, state, name, args, call_id
                    )
                except Exception as e:
                    logger.exception("Function call %s failed: %s", name, e)
                    result_text = json.dumps({"error": str(e)})
                try:
                    response_payload = json.loads(result_text)
                except json.JSONDecodeError:
                    response_payload = {"result": result_text}
                function_responses.append({
                    "id": call_id,
                    "name": name,
                    "response": response_payload,
                })
            if function_responses:
                await gemini_ws.send(json.dumps({
                    "toolResponse": {"functionResponses": function_responses}
                }))

        server_content = event.get("serverContent")
        if not server_content:
            continue

        model_turn = server_content.get("modelTurn") or {}
        for part in model_turn.get("parts") or []:
            inline_data = part.get("inlineData")
            if inline_data and inline_data.get("data"):
                await browser_ws.send_json({
                    "type": "audio_data",
                    "audio": inline_data["data"],
                })

        input_transcription = server_content.get("inputTranscription") or {}
        if input_transcription.get("text"):
            state.caller_transcript_buffer += input_transcription["text"]

        output_transcription = server_content.get("outputTranscription") or {}
        if output_transcription.get("text"):
            state.ai_transcript_buffer += output_transcription["text"]

        if server_content.get("interrupted"):
            await _flush_transcripts(browser_ws, state)
            await browser_ws.send_json({"type": "speech_started"})
            _update_session(state)

        if server_content.get("turnComplete"):
            await _flush_transcripts(browser_ws, state)
            await browser_ws.send_json({"type": "audio_done"})
            _update_session(state)


async def _handle_function_call(
    browser_ws: WebSocket,
    gemini_ws: websockets.WebSocketClientProtocol,
    state: CallState,
    name: str,
    args: dict,
    call_id: str,
) -> str:
    """Handle a function call from the model and return the tool response JSON."""
    logger.info("Function call: %s(%s)", name, json.dumps(args)[:200])
    owner = storage.owner
    result_text: str

    if name == "classify_caller":
        caller_type = args.get("caller_type", "")
        caller_name = args.get("caller_name")
        priority = args.get("priority", "low")
        language = args.get("language", "")
        is_scammer = args.get("is_scammer", False)

        state.caller_type = caller_type
        state.is_scammer = is_scammer
        if caller_name:
            state.caller_name = caller_name
        state.priority = priority
        if language and (not state.language_states or state.language_states[-1] != language):
            state.language_states.append(language)

        # Check if owner's call_preferences say to bypass this type
        pref_bypass = False
        if owner and owner.call_preferences and not state.is_bypass:
            ct_lower = caller_type.lower()
            accept_keywords = {"accept", "bypass", "pass", "connect", "forward", "allow", "yes", "want", "interested"}
            for pref_type, pref_action in owner.call_preferences.items():
                pt_lower = pref_type.lower()
                if pt_lower in ct_lower or ct_lower in pt_lower or any(w in ct_lower for w in pt_lower.split()):
                    action_words = set(pref_action.lower().split())
                    if action_words & accept_keywords or pref_action.lower().startswith("accept") or pref_action.lower().startswith("bypass"):
                        pref_bypass = True
                        logger.info("Preference bypass match: pref_type=%s, pref_action=%s, caller_type=%s", pref_type, pref_action, caller_type)
                        break

        # Mid-call bypass: saved contact escalated OR preference says bypass
        if not state.is_bypass and owner and (
            (state.is_saved_contact and priority == "high")
            or pref_bypass
        ):
            state.is_bypass = True
            state.priority = "high"
            new_prompt = bypass_prompt(owner, state.caller_name or caller_type)
            await gemini_ws.send(json.dumps({
                "contextUpdate": {
                    "systemInstruction": {"parts": [{"text": new_prompt}]}
                }
            }))
            reason = state.caller_name or caller_type
            await browser_ws.send_json({
                "type": "status",
                "status": "bypass",
                "message": f"Escalated to bypass: {reason}",
            })
            logger.info("Bypass triggered for: %s (pref_bypass=%s)", reason, pref_bypass)
        else:
            new_prompt_key = map_caller_type_to_prompt_key(caller_type, is_scammer)
            if new_prompt_key != state.current_prompt_key:
                state.current_prompt_key = new_prompt_key
                new_prompt = get_prompt(new_prompt_key, owner)
                await gemini_ws.send(json.dumps({
                    "contextUpdate": {
                        "systemInstruction": {"parts": [{"text": new_prompt}]}
                    }
                }))
                logger.info("Prompt swapped: %s -> %s", state.current_prompt_key, new_prompt_key)

        if is_scammer and state.phone_number:
            storage.flag_scammer(state.phone_number)

        if state.call_id:
            storage.update_call_log(
                state.call_id,
                type=caller_type,
                caller_name=state.caller_name,
                priority=priority,
                language_states=list(state.language_states),
            )
            log = storage.get_call_log(state.call_id)
            if log:
                await broadcaster.broadcast_call_update(log)

        await browser_ws.send_json({
            "type": "caller_info",
            "caller_type": caller_type,
            "caller_name": caller_name,
            "priority": priority,
            "language": language,
            "is_scammer": is_scammer,
        })

        result_text = json.dumps({"status": "classified", "type": caller_type})

    elif name == "save_basics":
        owner_name = args.get("owner_name", "")
        default_language = args.get("default_language", "english")
        storage.owner = OwnerProfile(name=owner_name, default_language=default_language)
        await browser_ws.send_json({
            "type": "onboarding_phase_complete",
            "phase": "basics_saved",
            "data": {"name": owner_name, "language": default_language},
        })
        result_text = json.dumps({"status": "saved", "name": owner_name})

    elif name == "show_contacts_form":
        await browser_ws.send_json({
            "type": "onboarding_phase_complete",
            "phase": "show_contacts",
        })
        result_text = json.dumps({"status": "form_shown"})

    elif name == "add_contact":
        contact_name = args.get("name", "")
        phone = args.get("phone_number", "")
        relationship = args.get("relationship", "")
        priority = args.get("priority", "medium")
        contact = None
        if contact_name and phone:
            contact = storage.add_contact(
                Contact(
                    name=contact_name,
                    phone_number=phone,
                    relationship=relationship or "",
                    priority=priority,
                )
            )
        await browser_ws.send_json({
            "type": "onboarding_phase_complete",
            "phase": "contact_added",
            "data": {
                "name": contact_name,
                "phone_number": phone,
                "relationship": relationship,
                "priority": priority,
            },
        })
        result_text = json.dumps({"status": "added", "name": contact_name})

    elif name == "contacts_done":
        await browser_ws.send_json({
            "type": "onboarding_phase_complete",
            "phase": "contacts_done",
        })
        result_text = json.dumps({"status": "done"})

    elif name == "save_preferences":
        if owner:
            owner.delivery_instructions = args.get("delivery_instructions", "")
            owner.call_preferences = args.get("call_preferences", {})
            owner.custom_rules = args.get("custom_rules", [])
            storage.owner = owner
        await browser_ws.send_json({
            "type": "onboarding_phase_complete",
            "phase": "preferences_saved",
            "data": args,
        })
        result_text = json.dumps({"status": "saved"})

    else:
        result_text = json.dumps({"error": f"Unknown function: {name}"})

    return result_text


def _update_session(state: CallState) -> None:
    """Update the conversation session in storage."""
    if state.mode != "call" or not state.phone_number:
        return

    session = storage.get_or_create_session(state.phone_number)
    session.history = list(state.conversation_history)
    session.caller_type = state.caller_type
    session.caller_name = state.caller_name
    session.current_prompt_key = state.current_prompt_key
    session.language_states = list(state.language_states)
    session.last_activity = time.time()


_FILLER_PATTERNS = {
    "bye", "goodbye", "thank you", "thanks", "ok", "okay", "alright",
    "sure", "hmm", "hello", "hi", "hey", "haan", "theek hai", "shukriya",
    "dhanyavaad", "accha", "bye bye", "take care", "good day",
}


def _is_filler(text: str) -> bool:
    """Check if a message is just a greeting, farewell, or filler."""
    cleaned = text.strip().lower().rstrip(".!?,")
    if len(cleaned) < 5:
        return True
    return cleaned in _FILLER_PATTERNS


def _extract_message(history: list[ConversationTurn]) -> str:
    """Extract the most meaningful caller message, skipping fillers."""
    caller_turns = [t for t in history if t.role == "caller"]
    if not caller_turns:
        return ""

    substantive = [t for t in caller_turns if not _is_filler(t.text) and len(t.text) > 10]
    if substantive:
        best = max(substantive, key=lambda t: len(t.text))
        return best.text

    return " ".join(t.text for t in caller_turns[-3:])


async def _finalize_call(state: CallState) -> None:
    """Finalize the call — update logs and session."""
    if state.mode != "call" or not state.call_id:
        return

    message = _extract_message(state.conversation_history)

    action = "took_message"
    if state.is_bypass:
        action = "bypassed"
    elif state.is_scammer:
        action = "blocked"
    elif state.current_prompt_key == "delivery":
        action = "gave_delivery_instructions"

    storage.update_call_log(
        state.call_id,
        message=message[:500],
        conversation_history=[t.model_dump() for t in state.conversation_history],
        type=state.caller_type or "unclear",
        caller_name=state.caller_name,
        priority=state.priority,
        language_states=list(state.language_states),
        action_taken=action,
    )

    _update_session(state)

    log = storage.get_call_log(state.call_id)
    if log:
        await broadcaster.broadcast_call_update(log)

    logger.info(
        "Call %d finalized: type=%s, priority=%s, action=%s",
        state.call_id, state.caller_type, state.priority, action,
    )
