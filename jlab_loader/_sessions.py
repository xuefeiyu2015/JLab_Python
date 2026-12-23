"""
Recording-session inventory for one date folder.

A date folder can hold several recording sessions, each tagged ``t<HHMM>`` in
its file names. Everything here works on file NAMES only (nothing is opened), so
it is cheap even for multi-GB files. Port of sessionKeyOf / findSessions /
printSessionInventory in BlackrockLoader.m.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

from . import _constants as C

_RE_ROLE_PREFIX = re.compile(r"^(?:[A-Za-z]+\d*-)+")
_RE_T_LABEL = re.compile(r"_(t\d+)_")


def as_prefixes(prefix) -> tuple[str, ...]:
    """A single prefix or a sequence of them, always as a tuple."""
    return (prefix,) if isinstance(prefix, str) else tuple(prefix)


def session_key_of(name: str) -> str:
    """File-name stem shared by every file of one session.

    Drops the extension and every leading role prefix (``Hub1-``, ``NSP-``, or
    stacked ``NSP-Hub1-``):
    ``NSP-Porthos_20261204_t1151_d7019_xxx_vis_sac.ns2`` ->
    ``Porthos_20261204_t1151_d7019_xxx_vis_sac``.
    """
    return _RE_ROLE_PREFIX.sub("", Path(name).stem)


def session_label_of(key: str) -> str:
    """``t1151`` from ``..._t1151_...``; the full key when there is no t-token."""
    m = _RE_T_LABEL.search(key)
    return m.group(1) if m else key


def group_sessions(
    names: list[str],
    *,
    spike_prefix=C.SPIKE_PREFIX,
    eye_marker: str = C.EYE_IDENTIFIER,
) -> list[dict]:
    """Group raw file names into recording sessions, sorted by key.

    A session is one comment .nev: a primary-prefix (HUB) file, or a fallback
    (NSP) file whose key has no primary file. Every other file belongs to the
    session whose key it shares.

    Each session is a dict with ``label`` (the t-token, or the full key when it
    is missing or shared by two sessions), ``key``, ``comment_nev``,
    ``spike_nevs`` (list), ``eye_file``, ``lfp_file``, ``photodiode_file``
    (None when absent) and ``other`` (list). Presence only: whether a file
    really carries comments or spikes is checked at load time.
    """
    names = sorted(n for n in names if not n.startswith("."))

    def has(name: str, prefix, ext: str) -> bool:
        low = name.lower()
        return low.endswith(f".{ext.lower()}") and low.startswith(
            tuple(p.lower() for p in as_prefixes(prefix))
        )

    by_key: dict[str, list[str]] = {}
    for n in names:
        by_key.setdefault(session_key_of(n), []).append(n)

    sessions = []
    for key in sorted(by_key):
        files = by_key[key]
        primary = [n for n in files if has(n, C.COMMENT_PREFIX_PRIMARY, "nev")]
        legacy = [n for n in files if has(n, C.COMMENT_PREFIX_LEGACY, "nev")]
        comments = primary or legacy
        if not comments:
            continue  # no comment .nev -> not a session
        spikes = [n for n in files if has(n, spike_prefix, "nev")]
        eye = [n for n in files if has(n, C.EYE_PREFIX, eye_marker)]
        lfp = [n for n in files if has(n, C.LFP_PREFIX, C.LFP_IDENTIFIER)]
        pd = [n for n in files if has(n, C.PHOTODIODE_PREFIX, C.PHOTODIODE_IDENTIFIER)]
        used = {*comments, *spikes, *eye, *lfp, *pd}
        sessions.append(
            {
                "label": session_label_of(key),
                "key": key,
                "comment_nev": comments[0],
                "spike_nevs": spikes,
                "eye_file": eye[0] if eye else None,
                "lfp_file": lfp[0] if lfp else None,
                "photodiode_file": pd[0] if pd else None,
                "other": [n for n in files if n not in used],
            }
        )

    counts = Counter(s["label"] for s in sessions)
    for s in sessions:
        if counts[s["label"]] > 1:
            s["label"] = s["key"]
    return sessions


def find_sessions(folder: str | Path, **kwargs) -> list[dict]:
    """``group_sessions`` over the files of one date folder ([] if it is missing)."""
    folder = Path(folder)
    if not folder.is_dir():
        return []
    return group_sessions([p.name for p in folder.iterdir() if p.is_file()], **kwargs)


def print_session_inventory(sessions: list[dict], folder: str | Path) -> None:
    """Print ``find_sessions``' result as the per-folder session log."""
    none = "-- none --"
    print(f"\n=== {len(sessions)} session(s) in {folder} ===")
    for i, s in enumerate(sessions, 1):
        pd = s["photodiode_file"] or "eye file (default channels), no separate file"
        print(f"  [{i}] {s['label']}   ({s['key']})")
        print(f"      comments  : {s['comment_nev'] or none}")
        print(f"      spikes    : {', '.join(s['spike_nevs']) or none}")
        print(f"      eye       : {s['eye_file'] or none}")
        print(f"      LFP       : {s['lfp_file'] or none}")
        print(f"      photodiode: {pd}")
        if s["other"]:
            print(f"      other     : {', '.join(s['other'])}")
    print("==========================================")
