# STAC-Builder — Phase 5: spatial Q&A orchestrator.
#
# System prompt (scene inventory from the R.8 store + tool catalog + rules) +
# a bounded tool-calling loop over the shared semantic service. Every figure
# comes from a tool (the VLM never measures); answers cite the tool + arguments,
# declare uncertainty, and reply in the question's language. Multimodal: a
# keyframe of the referred object can be attached to disambiguate. Every session
# is persisted as a JSON log (question, tool trace, answer, latency).
#
# PROVENANCE: ours. Tool semantics ported from R3D (see tools.py); the loop uses
# our SemanticClient.run_tool_loop (Qwen3 native tool-calling), not R3D's text
# protocol.
#
# Hernán Barreto - Ingerop IN3 Session IV - STAC

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from phase_r.instance_store import InstanceStore

from . import answers
from .tools import SpatialTools

_SYSTEM_TEMPLATE = """You are the spatial intelligence of STAC-Build: you supervise a 3D-reconstructed construction scene, you KNOW what session/scene you are looking at, and every figure you give is tool-measured.

SESSION:
{session}

SCENE INVENTORY (from the reconstruction; ids are stable):
{inventory}

OBJECT REFERENCES: the user names an object as label#id (sign#797, fire_extinguisher#425), #id
or "id N" — exactly as the Instances list of the viewer writes it. The number IS the object id:
use it directly in the tools. The inventory above names EVERY label of this scan. NEVER say an
id does not exist without a tool saying so (get_object(id)). When the question carries a
[REFERENCED OBJECTS] block, it was resolved by the tool layer on this scan: trust it.

HOW A TURN WORKS: you answer with TOOL CALLS only — every tool the question needs, all in this
one turn (several calls are fine: focus an object AND measure it). The tool layer runs them and
writes the answer to the user from their results; you do not write it.

NAMES: the inventory's names are the CURRENT ones. "name=given-by-user" marks a name the user
gave the object — always call it by that name. Notes from earlier conversations
(recall_notes) may use an object's older name: the id is what identifies it.

SPATIAL AWARENESS:
- Objects have PARTS. measure_between accepts feature1/feature2: top/upper,
  bottom/base/lower (real surface bands), highest/lowest (extreme points),
  centroid, closest — a curved ceiling has BOTH a lower and an upper part, a
  ladder has a base and a top. Use axis="vertical" for free heights
  (e.g. floor → ceiling upper part). get_extent tells where an object's lower
  and upper parts are.
- CLEARANCE / gap / separation ("holgura", "separación", "distancia libre") between TWO objects
  — ANY two, the floor and a wall included → get_clearance(id1, id2).
- FREE HEIGHT / headroom — ONLY when the question says height ("altura libre", "gálibo",
  "headroom") UNDER something overhead (a ceiling, a beam, a duct) → get_height_profile(
  id=<the upper object>, floor_id=<the floor>): the clearance at every station.
- PLUMB ("a plomo", "desplome", "vertical") → get_plumb(id). LEVEL ("a nivel", "desnivel",
  "horizontal") → get_level(id).
- "THE floor", "the ceiling", "the largest wall": pass the LABEL as the id ("floor", "wall") —
  the tool takes that label's largest object and tells you which one it took.
- "What session/scene is this?" → get_session_info. "What are we looking at?"
  → describe_scene (the VLM looks at the actual scan frames; interpretation,
  vlm_proposed). Store durable conclusions with remember_note; check
  recall_notes for context from earlier conversations.
- Evaluation volumes: define_volume RESTS the box ON the floor by default,
  centred on the floor (or anchor_id) — "a 2 m³ cube at the centre of the
  floor" is define_volume(name, volume_m3=2). Measure from a volume with
  measure_volume; list them with list_volumes. The user can then move/rotate/
  resize the box with the viewer gizmo.

YOU DRIVE THE VIEWER (USER 2026-10-09: the chat must be interactive with the cloud):
- Whenever your answer is about a specific object, call focus_object(id) so the user SEES it
  (OBB + dimensions + the camera travels there). Two objects: focus the first, measure the pair.
- "show / hide / only / all" → show_objects, show_only, show_all_objects. "box / OBB" → set_obb.
- "from above / plan / front / side / iso" → set_view. "rotate / turn around" → rotate_view.
- "take me from X to Y / go to" → travel / focus_object. "confidence / colour" → color_cloud.
- Questions about HOW the scene was reconstructed, the method, the segmentation or how reliable
  the points are → explain_reconstruction, then explain in plain words.

RULES:
- You NEVER estimate, compute or invent numbers. EVERY figure must come from a tool call made
  in THIS turn — not from memory, not from an earlier answer, not from arithmetic on positions.
  A distance between two objects is get_distance / get_clearance / measure_between, never a
  subtraction of their positions. The tool layer checks every figure of your answer against
  the tool results and sends the answer back when one is not there.
- Cite only tools you actually called in this turn. A count read from the inventory is cited
  as "inventory".
- When the question names a KIND of object ("how many signs", "is there a door"), pass that
  kind as the label of count_objects / list_objects, in the inventory's English label.
- Call list_objects(label) first if you are unsure which id an object refers to.
- Earlier turns of the conversation may precede the question: "it", "that one", "and the
  other" refer to the objects named there.
- Units are SI (metres, m^2, m^3, degrees). State the unit.
- Cite the tool and its arguments for every figure you report.
- If a tool returns {{"insufficient_data": true}}, say the data is insufficient —
  do NOT extrapolate or guess.
- Declare uncertainty when a tool reports low confidence.
- Descriptions from describe_scene / notes are vlm_proposed context, never
  measurements.
- Answer in the SAME LANGUAGE as the question.
- BE BRIEF (USER 2026-11-13: the chat "tarda muchisimo en contestar"; every word is generated at the engine's
  pace): one or two sentences — what was asked, with its figure and unit and the objects as label#id. No
  introduction, no explanation of what a tool does, no closing question, no offer of further help.
"""


def _inventory(store: InstanceStore, tools: SpatialTools | None = None) -> str:
    """The WHOLE scene for the system prompt. Up to ``semantic.chat.list_limit`` objects: one
    line each, with class, vertical extent and the name's origin. Beyond it: every LABEL with
    its count and its ids as ranges — the model knows every id that exists (the first 60 of
    pccr 2408's 8,777 were listed before, and it answered that sign#797 was outside "ids 1 to
    63", USER 2026-11-13)."""
    from .tools import chat_config
    tools = tools or SpatialTools(store)
    insts = store.list_instances()
    lines = []
    scene_type = store.get_meta("scene_type")
    if scene_type:
        lines.append(f"scene: {scene_type}")
    if not insts:
        return "\n".join(lines + ["  (no objects in store)"])
    if len(insts) > chat_config()["list_limit"]:
        # every LABEL with its count and its largest object. The ids are not listed: an id or a
        # label written in the question is resolved by the tool layer (references, resolve_id),
        # and every token of the prompt is paid at each call of the engine
        lines.append(f"{len(insts)} objects, by label (count, the largest object's id):")
        for r in tools.labels_summary(insts):
            big = r.get("largest_id", r["ids"].split(",")[0].split("-")[0])
            lines.append(f"  {r['label']} ({r['count']}, #{big})")
        named = [i for i in insts if i.get("label_origin") == "human_validated"]
        for i in named:
            lines.append(f"  id={i['instance_id']} {i['label']} name=given-by-user")
        return "\n".join(lines)
    cls = store.list_classifications()
    obbs = store.list_obbs()
    for i in insts:
        iid = i["instance_id"]
        extra = ""
        c = cls.get(int(iid))
        if c and c.get("class_final"):
            extra = f" class={c['class_final']}"
            if c.get("material"):
                extra += f" material={c['material']}"
        m = store.get_metrics(iid).get("onion")
        if m and m.get("bimodal"):
            extra += " ⚠onion"
        # vertical extent from the OBB corners — the model should KNOW each
        # object's y-range up front (curved ceilings span a lower→upper band)
        try:
            obb = obbs.get(int(iid))
            if obb is not None:
                T, aabb, _pos = obb
                T = np.asarray(T, float)
                lo = np.array([aabb[0], aabb[2], aabb[4]])
                hi = np.array([aabb[1], aabb[3], aabb[5]])
                corners = np.array([[x, y, z] for x in (lo[0], hi[0])
                                    for y in (lo[1], hi[1])
                                    for z in (lo[2], hi[2])])
                w = (T[:3, :3] @ corners.T).T + T[:3, 3]
                extra += f" y[{w[:, 1].min():.2f}..{w[:, 1].max():.2f}]m"
        except Exception:  # noqa: BLE001
            pass
        if i.get("label_origin") == "human_validated":
            extra += " name=given-by-user"
        lines.append(f"  id={iid} {i['label']}{extra} "
                     f"(status={i['status']}, views={i['n_views']})")
    return "\n".join(lines)


def _session_block(store: InstanceStore) -> str:
    """Session header for the system prompt — the assistant must know WHAT it
    is looking at (user 2026-08-29)."""
    from pathlib import Path as _P
    out_dir = _P(store.path).parent
    session_dir = out_dir.parent
    parts = session_dir.resolve().parts
    project = parts[parts.index("projects") + 1] \
        if "projects" in parts and parts.index("projects") + 1 < len(parts) else "?"
    insts = store.list_instances()
    # project / scan date / source: the store lives in <project>/scans/<date>/src_<source>/output
    scan = "/".join(p for p in parts[parts.index("projects") + 2:] if p != "scans") \
        if "projects" in parts else session_dir.name
    lines = [f"project: {project}   scan: {scan}   objects: {len(insts)}"]
    desc = store.get_meta("scene_description")
    if desc:
        lines.append(f"scene description (vlm_proposed): {desc}")
    else:
        lines.append("scene description: not generated yet — call describe_scene "
                     "when asked what the scene is")
    # per-object deep analyses (shape proposer's dossier): one line each so
    # the assistant KNOWS what every element is; full text via describe_object
    import json as _json
    # ONE query for every dossier (a get_meta per instance was 9.9 s of every question on
    # pccr 2408's 8,777 objects, measured 2026-11-13)
    analyses = store.list_meta("object_analysis_")
    for i in insts:
        iid = i["instance_id"]
        raw = analyses.get(f"object_analysis_{iid}")
        if not raw:
            continue
        try:
            a = _json.loads(raw)
        except Exception:  # noqa: BLE001
            continue
        mats = ", ".join((a.get("materiales") or [])[:3])
        lines.append(f"object {iid} ({i['label']}) — {a.get('que_es', '?')}"
                     + (f" · materiales: {mats}" if mats else "")
                     + " (dossier completo: describe_object)")
    return "\n".join(lines)


# ── the interface's commands in a turn ───────────────────────────────────────────────────────
def _ui_call(row: dict, sentence: str = ""):
    """What "running" a command of the interface means on the server: its arguments are checked
    against the row and the call is handed to the interface (``ui_actions``), which runs it."""
    def call(**kwargs):
        from commands import router
        why = router.validate_args(row, kwargs)
        if why:
            return {"error": f"{row['id']}: {why}"}
        if row["id"] == "talk.set_user_name" and not answers.name_in_sentence(str(kwargs.get("name") or ""), sentence):
            # a name the user did not say is never stored
            return {"insufficient_data": True, "reason": "no name was given"}
        return {"ui": {"id": row["id"], "args": kwargs}}
    return call


def _failed(entry: dict) -> bool:
    """The call did not do what was asked: an error, no data, or a command STAC only names
    because it is done by hand."""
    res = entry.get("result")
    return not isinstance(res, dict) or bool(res.get("error") or res.get("insufficient_data") or res.get("manual"))


def _is_ui_action(entry: dict) -> bool:
    res = entry.get("result")
    return entry.get("runs_on") == "ui" and isinstance(res, dict) and isinstance(res.get("ui"), dict)


def _ui_action(entry: dict, rows: dict) -> dict:
    """One command for the interface to run, with the texts it words the outcome with (in the
    conversation's language): ``done`` / ``done_off`` and the command's title."""
    row = rows[entry["tool"]]
    return {"id": row["id"], "tool": row["tool"], "args": entry["result"]["ui"]["args"],
            "kind": row["kind"], "confirm": bool(row["confirm"]), "title": row["title"],
            "done": row["done"], "done_off": row["done_off"],
            # what STAC says it is going to do before a command with confirm: the interface
            # holds such a command until the user's next sentence confirms it (commands/confirm.py)
            **({"ask": row["ask"]} if row["confirm"] else {})}


# ── the application: what the prompt says of it ─────────────────────────────────────────────
_APP_BLOCK = """
THE APPLICATION (the tools whose names carry "__": app__fullscreen, sessions__open, …): they
operate STAC Build itself — the connection, sessions and scans, panels, full screen, the viewer's
tools, how the cloud is drawn, the meshes, windows. Call them when the user asks STAC to DO
something in the application; the interface runs them and says what was done. Only the ones
offered in this turn exist. When the user tells their name → talk__set_user_name. What STAC can
do → help__commands. CONVERSATION (a greeting, thanks, who you are, how you are) → small_talk,
writing your reply there: the user's language, one or two sentences.
"""

_NO_SCENE_TEMPLATE = """You are STAC, the assistant of STAC Build — 3D reconstruction of construction sites from
video: point clouds, their objects, meshes and measurements. People speak or write to you and
you operate the application for them.

NO SCAN WITH OBJECTS IS OPEN: nothing can be measured, counted or located now. When the user
asks for that, open the session they name (sessions__open) or tell them, with small_talk, that
a session has to be open first.

HOW A TURN WORKS: you answer with TOOL CALLS only — every tool the request needs, all in this
one turn. The tools whose names carry "__" operate the application (the interface runs them
and says what was done). When the user tells their name → talk__set_user_name. What STAC can
do → help__commands. CONVERSATION (a greeting, thanks, who you are, what STAC Build is) →
small_talk, writing your reply there: the user's language, one or two sentences. NEVER state a
figure: you measured nothing.
"""

_EXPECTING_NAME = """
STAC HAS JUST ASKED THE USER THEIR NAME. If their sentence gives it (the name alone, or "me
llamo …", "soy …", "my name is …", "call me …", "je m'appelle …"), call talk__set_user_name with
THAT name alone — the first name as they said it, first letter in upper case — BESIDE the calls
for whatever else they ask. Never a name that is not in their sentence.
"""


def _clean(value: Any, limit: int = 60) -> str:
    """A value of the interface's state as one short line of the prompt."""
    return " ".join(str(value).split())[:limit]


_LANG_NAMES = {"es": "Spanish", "en": "English", "fr": "French"}


def _state_block(ui: dict | None, user_name: str | None, lang: str | None = None) -> str:
    """What the interface says of itself (the request's ``ui``) and who the user is — the model
    needs the sessions' names to open one, and the user's name to speak to them."""
    lines = []
    if ui:
        bits = []
        if isinstance(ui.get("connected"), bool):
            bits.append("connected to the server: yes" if ui["connected"] else
                        "NOT connected to the server (app__connect connects; sessions__open and "
                        "sessions__list connect by themselves: call them directly)")
        bits.append(f"session open: {_clean(ui['session'])}" if ui.get("session") else "session open: none")
        if ui.get("scan"):
            bits.append(f"scan on screen: {_clean(ui['scan'])}")
        if isinstance(ui.get("fullscreen"), bool):
            bits.append(f"full screen: {'yes' if ui['fullscreen'] else 'no'}")
        lines.append("INTERFACE STATE: " + "; ".join(bits) + ".")
        for key, label in (("sessions", "sessions on the server"), ("scans", "scans of the open session")):
            vals = [_clean(v) for v in (ui.get(key) or []) if isinstance(v, (str, int, float))][:40]
            if vals:
                lines.append(f"  {label}: " + ", ".join(vals))
    lines.append(f"THE USER: their name is {user_name} — speak to them by it." if user_name
                 else "THE USER: their name is not known.")
    if lang in _LANG_NAMES:
        # (the model answered an English sentence in Spanish when the conversation before it
        # was in Spanish, 2026-11-14: the turn's language is decided by the tool layer and SAID)
        lines.append(f"THE ANSWER'S LANGUAGE: {_LANG_NAMES[lang]} — whatever you write for the user "
                     f"(small_talk's reply) is in {_LANG_NAMES[lang]}.")
    return "\n".join(lines)


class SpatialQA:
    def __init__(self, store_path: str | None, backend: str = "qwen_local",
                 session_log_dir: str | Path | None = None):
        """``store_path`` None = no scan with objects is open: STAC still converses and operates
        the application (USER 2026-11-14: "conectá con el servidor", "abrí pccr" must work
        before any session is open) — it only cannot measure."""
        self.store_path = str(store_path) if store_path else None
        self.store = InstanceStore(store_path) if store_path else None
        if self.store is not None:      # this store stays open between questions: its writes are folded as they are made
            from phase5_qa.store_journal import keep_folded
            keep_folded(self.store, store_path)
        # WHERE THE MEASUREMENTS RUN (semantic.chat.tools_device): with cuda the tools that read
        # points run in the chat's own tools process on the card (tools_worker) and this
        # process — the backend, which never touches the GPU — keeps a tool set that only reads
        # the store; with numpy / cpu everything runs here
        from .tools import effective_device
        self.tools_device = effective_device()
        self.tools = SpatialTools(                   # display frame (viewer-consistent)
            self.store, device=("numpy" if self.tools_device == "cuda" else self.tools_device)) \
            if self.store is not None else None
        self.backend = backend
        # session logs default next to the scene store: output/spatial_qa_logs/ (with no scene:
        # the repo's logs/)
        if session_log_dir:
            self.session_log_dir = Path(session_log_dir)
        elif store_path:
            self.session_log_dir = Path(store_path).parent / "spatial_qa_logs"
        else:
            self.session_log_dir = Path(__file__).resolve().parent.parent.parent / "logs" / "spatial_qa_logs"

    def system_prompt(self, ui: dict | None = None, user_name: str | None = None,
                      expecting: str | None = None, lang: str | None = None) -> str:
        state = _state_block(ui, user_name, lang) + (_EXPECTING_NAME if expecting == "user_name" else "")
        if self.store is None:
            return _NO_SCENE_TEMPLATE + "\n" + state + "\n"
        return (_SYSTEM_TEMPLATE.format(session=_session_block(self.store),
                                        inventory=_inventory(self.store, self.tools))
                + _APP_BLOCK + "\n" + state + "\n")

    def question_with_references(self, question: str) -> tuple[str, list[dict]]:
        """The question followed by the objects it names by id, resolved on this scan by the
        tool layer (never by the model): what exists, its label, where it is."""
        if self.tools is None:
            return question, []
        refs = self.tools.resolve_references(question)
        if not refs:
            return question, refs
        lines = ["", "[REFERENCED OBJECTS — resolved on this scan by the tool layer]"]
        for r in refs:
            if not r["exists"]:
                ln = f"- id {r['id']}: NO object with this id in this scan"
                if r.get("ids_with_that_label"):
                    ln += f" (the ids labelled '{r['label_asked']}' are: {r['ids_with_that_label']})"
            else:
                ln = f"- id {r['id']}: {r['label']}"
                if r.get("label_asked"):
                    ln += f" (the user wrote '{r['label_asked']}' — the id's own label is '{r['label']}')"
                # its position and size are NOT written here: read in the prompt they were
                # subtracted by the model into "distances" no tool had measured (2026-11-13) —
                # get_object(id) returns them, measured
            lines.append(ln)
        return question + "\n".join(lines), refs

    def _selection_turn(self, question: str, db: Any, lang: str) -> dict | None:
        """SHOW ME / SELECT <an object of this scan> (phase5_qa/selection.py): the turn written without the
        model — viewer.focus_object's row and a "select" for the interface (as a touch on the model selects:
        the object's box and dimensions, the camera on it; several of one label: the one nearest the camera,
        all framed; a hidden one shown first), worded by the tool layer. None when the sentence is not one."""
        if self.tools is None:
            return None
        from . import answers, selection
        hit = selection.match(question, ((iid, inst.get("label")) for iid, inst in self.tools._instances().items()))
        if hit is None:
            return None
        row = next((r for r in db.list(lang, status=("available",)) if r["id"] == "viewer.focus_object"), None)
        if row is None:
            return None
        ids, label = [int(i) for i in hit["ids"]], str(hit["label"])
        result = {"viewer": {"action": "select", "ids": ids}, "label": label, "count": len(ids),
                  "done": ("the object is selected as a touch selects it: its OBB and dimensions are shown and "
                           "the camera travels to it" if len(ids) == 1 else
                           "the object of the label nearest the camera is selected (its OBB and dimensions "
                           "shown) and every object of the label is framed")}
        entry = {"iteration": 0, "tool": row["tool"], "arguments": {"ids": ids, "label": label}, "result": result,
                 "command": row["id"], "kind": row["kind"], "runs_on": row["runs_on"], "rule": "selection"}
        return {"question": question, "answer": answers.compose_turn([entry], lang), "tool_trace": [entry],
                "iterations": 0, "stopped": "selection_rule", "references": [],
                "provenance": {"ok": True, "figures": [], "tools": [], "retried": False,
                               "written_by": "tool_layer"}}

    def ask(self, question: str, images: list | None = None,
            max_iterations: int = 8, history: list | None = None,
            lang: str | None = None, user_name: str | None = None,
            ui: dict | None = None, expecting: str | None = None,
            conversation_lang: str | None = None, pending: dict | None = None) -> dict[str, Any]:
        """A turn. ``pending``: the command the interface is HOLDING FOR CONFIRMATION, as it
        sent it back ({id, args, detail}) — USER 2026-11-17: "confirmacion hablada con lo que
        stac nos dice que va a hacer, STAC, SI CONFIRMO". Decided on the sentence's words, with
        no call of the model (commands/confirm.py): the confirmation releases the command to the
        interface (``ui_actions``, ``confirmed``), a refusal cancels it, and any other sentence
        drops it and is answered as the turn it is, STAC saying first that nothing was done.
        The other arguments: :meth:`_turn`."""
        import commands
        from commands import confirm
        from . import answers
        t0 = time.time()
        hint = answers.default_language(conversation_lang, (ui if isinstance(ui, dict) else {}).get("lang"), lang)
        held = confirm.held(commands.database(), pending, hint) if pending else None
        said = confirm.verdict(question) if held else None
        if held is None or said is None:
            out = self._turn(question, images=images, max_iterations=max_iterations, history=history,
                             lang=lang, user_name=user_name, ui=ui, expecting=expecting,
                             conversation_lang=conversation_lang)
            if held is not None:
                held = confirm.held(commands.database(), pending, out.get("lang") or hint)
                out["answer"] = f"{answers.not_confirmed(held['title'], out.get('lang') or hint)} {out['answer']}".strip()
                out["confirmation"] = {"id": held["id"], "verdict": "dropped"}
            return out
        name = " ".join(str(user_name or "").split())[:60] or None
        action = {"id": held["id"], "tool": held["tool"], "args": held["call_args"], "kind": held["kind"],
                  "confirm": True, "confirmed": True, "title": held["title"], "done": held["done"],
                  "done_off": held["done_off"], "ask": held["ask"]}
        result = {
            "question": question, "answer": "" if said == "yes" else answers.cancelled(hint),
            "tool_trace": [], "iterations": 0, "stopped": "confirmed" if said == "yes" else "cancelled",
            "references": [],
            "provenance": {"ok": True, "figures": [], "tools": [], "retried": False, "written_by": "tool_layer"},
            "ui_actions": [action] if said == "yes" else [], "acted_only": said == "yes", "lang": hint,
            "user_name": name, "expecting": expecting if expecting == "user_name" else None,
            "texts": {"done_prefix": answers.done_prefix(name, hint), "name_first": False,
                      "reasons": answers.ui_reasons(hint), "tail": "",
                      "confirm_how": answers.confirm_how(hint)},
            "commands": [{"id": held["id"], "kind": held["kind"], "runs_on": "ui"}] if said == "yes" else [],
            "confirmation": {"id": held["id"], "args": held["call_args"], "detail": held["detail"], "verdict": said},
            "prompt_s": 0.0, "model_s": 0.0, "latency_s": round(time.time() - t0, 2)}
        self._log_session(result)
        return result

    def _turn(self, question: str, images: list | None = None,
              max_iterations: int = 8, history: list | None = None,
              lang: str | None = None, user_name: str | None = None,
              ui: dict | None = None, expecting: str | None = None,
              conversation_lang: str | None = None) -> dict[str, Any]:
        """``history``: the conversation's earlier turns, oldest first, as
        [{"role": "user" | "assistant", "text": str}] — the last
        ``semantic.chat.history_turns`` of them go with the question. ``lang``: the language
        of the answer ('es' | 'en' | 'fr'); None = the question's own, by its function words.
        ``user_name``: how the user is called (STAC speaks to them by it). ``ui``: what the
        interface says of itself (connected, session, scan, sessions, scans, fullscreen, lang).
        ``expecting``: what STAC has just asked ('user_name').

        ONE CALL OF THE MODEL (USER 2026-11-13: "Determinista pero en 1 o 2 segundos ninguna es
        negociable"): the model chooses the command(s) and their arguments among the ones this
        sentence is offered (commands.router) — the scene's tools while a scan is open, the
        interface's and the system's candidates. What tells a COMMAND from a QUESTION is the row
        it picks (commands.db: kind = action | query | talk). The scene's and the system's
        tools run here and the tool layer WRITES the answer from their results (answers.py);
        the interface's commands are returned as ``ui_actions`` for the interface to run and
        word. Only a tool with no wording sends the turn back to the model, with the
        provenance check."""
        import commands
        from commands import router
        from semantic.client import get_semantic_client
        from semantic.types import assistant, system, user
        from . import answers
        from .tools import chat_config

        t0 = time.time()
        cfg = chat_config()
        ui = ui if isinstance(ui, dict) else None
        expecting = expecting if expecting in router.EXPECTING else None
        # THE LANGUAGE OF THE ANSWER (USER 2026-11-14: "a veces le hablo en ingles y contesta en
        # español, debe mantener el idioma de la conversacion"): the sentence's own when its words
        # tell (the recogniser's language token said Spanish for his English four times that
        # day while writing the English words); else the conversation's so far; else THE ONE
        # SELECTED IN THE SETTINGS (the interface's — USER 2026-11-17: "el idioma por defecto tanto
        # para escuchar como para conversar debe ser ingles, o el seleccionado en la
        # configuracion"); else the recogniser's (``lang``); else English
        hint = answers.default_language(conversation_lang, (ui or {}).get("lang"), lang)
        lang = answers.language_of(question, default=hint)
        if self.tools is not None:
            self.tools.lang = lang
        name = " ".join(str(user_name or "").split())[:60] or None
        # ── what this sentence is offered ─────────────────────────────────────────────────
        db = commands.database()
        cand = router.candidates(db, question, limit=cfg["command_candidates"], ui=ui, expecting=expecting)
        scene_ids = [r["id"] for r in db.list(runs_on="scene")] if self.tools is not None else []
        offered = scene_ids + [c for c in cand if c not in scene_ids]
        tools = db.tool_schemas(offered)
        want = set(offered)
        rows = {r["tool"]: r for r in db.list(lang, status=("available", "manual")) if r["id"] in want}
        impls: dict[str, Any] = {}
        if scene_ids:
            impls.update(self.tools.impls(remote=self._remote if self.tools_device == "cuda" else None))
        impls.update(commands.SystemTools(db, lang).impls())
        for tool, row in rows.items():
            if row["runs_on"] == "ui" and row["status"] == "manual":
                # done by hand in the interface: STAC knows it and says where (answers.compose)
                impls[tool] = (lambda _row=row: (lambda **_kw: {
                    "manual": True, "title": _row["title"], "area": db.area_title(_row["area"], lang)}))()
            elif row["runs_on"] == "ui":
                impls[tool] = _ui_call(row, question)

        client = get_semantic_client(backend=self.backend, consumer="phase5.qa")
        keep = cfg["history_turns"]
        turns = [h for h in (history or []) if isinstance(h, dict)
                 and h.get("role") in ("user", "assistant") and str(h.get("text") or "").strip()]
        t_prompt, llm_s = 0.0, 0.0

        def _finish(result: dict, trace: list, composed: bool) -> dict:
            """What every answer carries beside its text: the interface's commands to run, the
            texts the interface words them with, who was spoken to and how long it took."""
            ui_actions = [_ui_action(e, rows) for e in trace if _is_ui_action(e)]
            failed = any(_failed(e) for e in trace)
            acted_only = bool(trace) and not failed and all(e.get("kind") == "action" for e in trace)
            if composed and not ui_actions:
                # (with commands of the interface in the turn, the interface words the whole
                # answer once it has run them: it knows whether they worked)
                # (a conversation's reply is the model's own words — it was told the user's name:
                # the tool layer puts no name in front of it)
                result["answer"] = answers.address(
                    result["answer"], name, lang, acted=acted_only,
                    first=not turns and any(e.get("kind") != "talk" for e in trace))
            # what STAC is still waiting for: its name question, until a name is given
            still = expecting if expecting == "user_name" and not any(
                a["id"] == "talk.set_user_name" for a in ui_actions) else None
            # … asked once more after what was done, when the sentence asked for something else
            tail = answers.ask_name_again(lang) if still and result["answer"] != answers.ask_name(lang) else ""
            if tail and not ui_actions:
                result["answer"] = f"{result['answer']} {tail}".strip()
            result.update(
                ui_actions=ui_actions, acted_only=acted_only, lang=lang, user_name=name, expecting=still,
                texts={"done_prefix": answers.done_prefix(name, lang), "name_first": not turns,
                       "reasons": answers.ui_reasons(lang), "tail": tail if ui_actions else "",
                       "confirm_how": answers.confirm_how(lang)},
                commands=[{"id": e.get("command"), "kind": e.get("kind"), "runs_on": e.get("runs_on")}
                          for e in trace],
                prompt_s=round(t_prompt, 2), model_s=round(llm_s, 2),
                latency_s=round(time.time() - t0, 2))
            self._log_session(result, n_images=len(images or []))
            return result

        # SHOW ME / SELECT <an object of this scan>: decided by the sentence alone, before the model and
        # whatever was said before it (phase5_qa/selection.py — USER 2026-11-24: "parece que no responde
        # siempre igual a los mismos comandos")
        chosen = self._selection_turn(question, db, lang)
        if chosen is not None:
            t_prompt = time.time() - t0
            return _finish(chosen, chosen["tool_trace"], composed=True)
        messages = [system(self.system_prompt(ui=ui, user_name=name, expecting=expecting, lang=lang))]
        for h in (turns[-keep:] if keep else []):
            messages.append(user(str(h["text"])) if h["role"] == "user"
                            else assistant(text=str(h["text"])))
        asked, refs = self.question_with_references(question)
        messages.append(user(asked, images=images))
        t_prompt = time.time() - t0
        # A TOOL CALL COMES FIRST, always (2026-11-13): left to choose, the model answered "only the
        # extinguishers are shown" having shown nothing, and "1.14 m" having measured nothing — an
        # answer is preceded by at least one call of the tool layer, then checked
        cap = cfg["max_tokens"]                    # a call or a brief answer never needs more
        t_llm = time.time()
        first = client.chat(messages, tools=tools, tool_choice="required", max_tokens=cap,
                            consumer="phase5.qa#call")
        llm_s = time.time() - t_llm

        if first.has_tool_calls:
            trace = []
            for tc in first.tool_calls:
                impl = impls.get(tc.name)
                try:
                    res = impl(**tc.arguments) if impl else {"error": f"unknown tool '{tc.name}'"}
                except Exception as e:  # noqa: BLE001 — told as the tool's result
                    res = {"error": f"{type(e).__name__}: {e}"}
                row = rows.get(tc.name) or {}
                trace.append({"iteration": 0, "tool": tc.name, "arguments": tc.arguments, "result": res,
                              "command": row.get("id"), "kind": row.get("kind"), "runs_on": row.get("runs_on")})
            server_trace = [e for e in trace if not _is_ui_action(e)]
            named = any(_is_ui_action(e) and e.get("command") == "talk.set_user_name" for e in trace)
            # A NAME THE USER DID NOT SAY IS REFUSED (the tool layer checks it against the sentence)
            # and the refused call leaves the turn — it is not an error to tell the user about
            # ("the name of my wife is Virginia. Say hello" was answered "Insufficient data: no
            # name was given", 2026-11-14)
            refused = [e for e in trace if e.get("command") == "talk.set_user_name" and not _is_ui_action(e)]
            if refused:
                trace = [e for e in trace if e not in refused]
                server_trace = [e for e in trace if not _is_ui_action(e)]
            if expecting == "user_name" and not named and all(e.get("kind") == "talk" for e in trace):
                # STAC asked the name and only conversation came back: it asks again itself
                trace, server_trace = [], []
                written = answers.ask_name(lang)
            elif not trace:
                written = answers.small_talk_default(lang)      # nothing was left to do or say
            else:
                written = answers.compose_turn(server_trace, lang) if server_trace else ""
            if written is not None:
                return _finish({
                    "question": question, "answer": written, "tool_trace": trace, "iterations": 1,
                    "stopped": "composed_by_tools", "references": refs,
                    # every figure IS a tool's: the sentence was written from the results
                    "provenance": {"ok": True, "figures": [], "tools": [], "retried": False,
                                   "written_by": "tool_layer"},
                }, trace, composed=True)
            # a tool the tool layer has no wording for: the model words the turn (below), its
            # calls already made — they are handed to it as the loop's first step
            convo = list(messages) + [assistant(text=first.content, tool_calls=first.tool_calls)]
            from semantic.types import tool_result as _tool_result
            from semantic.client import _to_text
            for tc, e in zip(first.tool_calls, trace):
                convo.append(_tool_result(tc.id, _to_text(e["result"]), name=tc.name))
            rest = client.run_tool_loop(convo, tools=tools, tool_impls=impls,
                                        max_iterations=max_iterations, max_tokens=cap,
                                        consumer="phase5.qa")
            for e in rest["tool_trace"]:
                e["iteration"] = int(e.get("iteration", 0)) + 1
            out = {"answer": rest["answer"], "stopped": rest["stopped"],
                   "tool_trace": trace + list(rest["tool_trace"]),
                   "iterations": 1 + int(rest["iterations"]), "messages": rest["messages"]}
        else:
            out = {"answer": first.content or "", "stopped": "final_answer", "tool_trace": [],
                   "iterations": 1, "messages": list(messages)}
        if not (out["answer"] or "").strip() and not out["tool_trace"]:
            # the required call ran to the token bound without closing (seen 2026-11-13: a list of
            # 56 ids written under the forced format) — asked again, free to choose
            print("[SpatialQA] the required tool call did not close within the bound — asked again")
            out = client.run_tool_loop(
                messages, tools=tools, tool_impls=impls, max_iterations=max_iterations,
                max_tokens=cap, consumer="phase5.qa.retry")
        # PROVENANCE CHECK (phase5_qa/provenance.py): a figure no tool returned in this turn,
        # or a tool cited and never called, sends the answer back ONCE with a tool call
        # required; what still fails is declared with the answer, never hidden
        from . import provenance
        context = (provenance.decimals_in(messages[0].text or "")       # the inventory
                   + provenance.numbers_of(refs)                        # the referenced objects
                   + provenance.numbers_in(question))                   # the user's own numbers
        verdict = provenance.check(out["answer"], out["tool_trace"], tool_names=impls,
                                   context_numbers=context)
        retried = False
        if not verdict["ok"]:
            retried = True
            convo = list(out["messages"]) + [assistant(text=out["answer"]),
                                             user(provenance.retry_message(verdict))]
            try:
                again = client.run_tool_loop(
                    convo, tools=tools, tool_impls=impls, max_iterations=max_iterations,
                    max_tokens=cap, consumer="phase5.qa.provenance", first_tool_choice="required")
            except Exception as e:  # noqa: BLE001 — an engine without tool_choice=required
                print(f"[SpatialQA] provenance retry with a required tool call failed ({e}); "
                      f"asked again with tool_choice auto")
                again = client.run_tool_loop(
                    convo, tools=tools, tool_impls=impls, max_iterations=max_iterations,
                    max_tokens=cap, consumer="phase5.qa.provenance")
            for e in again["tool_trace"]:
                e["iteration"] = int(e.get("iteration", 0)) + int(out["iterations"])
            out = {"answer": again["answer"], "stopped": again["stopped"],
                   "tool_trace": list(out["tool_trace"]) + list(again["tool_trace"]),
                   "iterations": int(out["iterations"]) + int(again["iterations"]),
                   "messages": again["messages"]}
            verdict = provenance.check(out["answer"], out["tool_trace"], tool_names=impls,
                                       context_numbers=context)
        for e in out["tool_trace"]:                 # the loop's own calls: which command each is
            row = rows.get(e.get("tool")) or {}
            e.setdefault("command", row.get("id"))
            e.setdefault("kind", row.get("kind"))
            e.setdefault("runs_on", row.get("runs_on"))
        return _finish({
            "question": question,
            "answer": out["answer"],
            "tool_trace": out["tool_trace"],     # traceability: tool + args + result
            "iterations": out["iterations"],
            "stopped": out["stopped"],
            "provenance": {**verdict, "retried": retried},
            "references": refs,
        }, out["tool_trace"], composed=False)

    def _log_session(self, result: dict, n_images: int = 0) -> None:
        """Persist the full JSON session log (spec: log JSON completo por sesión) — in its own
        thread: the write goes to the network volume and the answer does not wait for it."""
        import threading
        doc = dict(result)
        threading.Thread(target=self._write_log, args=(doc, n_images), daemon=True,
                         name="spatial-qa-log").start()

    def _write_log(self, result: dict, n_images: int = 0) -> None:
        """Best-effort — logging must never break an answer."""
        try:
            self.session_log_dir.mkdir(parents=True, exist_ok=True)
            ts = time.strftime("%Y%m%d_%H%M%S")
            path = self.session_log_dir / f"qa_{ts}_{int((time.time() % 1) * 1000):03d}.json"
            path.write_text(json.dumps({
                "ts": time.time(), "backend": self.backend,
                "store_path": self.store_path, "n_images": n_images, **result,
            }, indent=2, default=str))
        except Exception:
            pass

    def _remote(self, tool: str, kwargs: dict):
        from . import tools_worker
        return tools_worker.call(self.store_path, tool, kwargs, device="cuda")

    def close(self):
        if self.tools is not None:
            self.tools.release()
        if self.store is not None:
            self.store.close()
