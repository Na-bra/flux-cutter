"""The people you have named, remembered across every video you open.

A name used to belong to one video's kept scan. Naming Jamie Lee in season
1 did nothing for season 2, and `batch --person` could only find a name in
the folder it was given. This keeps every named card's face, by name, so
any later scan can say "this looks like Jamie Lee" and a batch run can find
them by name anywhere.

It is an index, not a second copy of the naming. Whenever a kept scan is
saved (app/scans.py), its named cards replace whatever that scan said
before -- so naming, renaming and clearing a name all reach the library
the moment they reach the scan, and nothing has to be kept in step by hand.
Faces outlive the scan they came from: a scan pruned to save space still
taught the library what the person looks like.

One face per person per video, not one average for everyone: a character
across a season changes lighting, costume and age, and matching against
each face they have been seen with keeps the variety an average would blur.

Matching is the rule used everywhere else -- the mode's similarity floor,
and a margin over the runner-up -- in both directions: the person's best
card must be clear of the scan's other cards, and that card's best person
clear of the library's other people. A suggestion is only ever that; it
names nothing until someone says yes.
"""

from __future__ import annotations

import base64
import functools
import io
import json
import os
import tempfile
import threading
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.faces.reference import DEFAULT_MATCH_MARGIN

LIBRARY_FORMAT = 1


def library_dir() -> Path:
    """Beside the model and scan caches, but not inside the scans, so
    clearing kept scans does not forget who anybody is.

    FLUXCUTTER_PEOPLE_DIR overrides it, which is what the tests use.
    """
    override = os.environ.get("FLUXCUTTER_PEOPLE_DIR")
    if override:
        return Path(override).expanduser()
    from app.models import cache_dir

    return cache_dir().parent / "people"


def _path() -> Path:
    return library_dir() / "people.json"


# One change to the library at a time. The window saves from more than one
# thread -- a scan arriving on the queue's, a name or a "not them" on the
# page's -- and each save reads the file, changes it and writes it back, so
# two at once lost whichever finished first (#77). Re-entrant because a
# rename saves kept scans, and saving a scan records it here.
_LOCK = threading.RLock()


def _locked(function):
    @functools.wraps(function)
    def wrapper(*args, **kwargs):
        with _LOCK:
            return function(*args, **kwargs)

    return wrapper


# A picture per person per video, for the window's People panel: small,
# because it sits in a JSON file beside everyone else's and is drawn at
# the size of a fingernail, and JPEG because a face crop is a photograph.
PICTURE_SIZE = 72
PICTURE_QUALITY = 82


@dataclass(frozen=True)
class KnownPerson:
    """Someone named in at least one video, with each face they were named on."""

    name: str
    space: str
    faces: np.ndarray  # (videos, dimensions), unit vectors
    videos: int
    # (video file name, JPEG as base64) for each video that has a picture,
    # in the order they were named. Empty for faces saved before pictures
    # were kept, until that video is next saved.
    pictures: tuple[tuple[str, str], ...] = ()
    # Every video named in, by file name where it is known.
    video_names: tuple[str, ...] = ()


@dataclass(frozen=True)
class Suggestion:
    """A card that looks like somebody already named elsewhere."""

    card: int
    name: str
    similarity: float


def _unit(vector) -> np.ndarray | None:
    if vector is None:
        return None
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return vector / norm if norm > 0 else None


def _picture(group) -> str | None:
    """The card's own face, small, as base64 JPEG. None when there is none."""
    representative = getattr(group, "representative_observation", None)
    crop = getattr(representative, "face_crop", None)
    if crop is None:
        return None
    try:
        from PIL import Image

        image = Image.fromarray(np.asarray(crop, dtype=np.uint8)).convert("RGB")
        image.thumbnail((PICTURE_SIZE, PICTURE_SIZE))
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=PICTURE_QUALITY)
        return base64.b64encode(buffer.getvalue()).decode("ascii")
    except (ValueError, OSError, TypeError):
        return None


def _space_of(group) -> str | None:
    return next(
        (o.embedding_space for o in group.observations if o.embedding_space),
        None,
    )


@_locked
def _ensure() -> None:
    """Fills the library from the kept scans the first time it is used.

    People named before the library existed are in those scans already;
    without this the first save would create an empty library and they
    would never be found. Once only -- the file existing is the record.
    """
    if _path().exists():
        return
    from app import scans

    people: dict = {}
    _write(people)
    for entry in scans.entries():
        kept = scans.load(entry.path.stem)
        if kept is not None and any(group.name for group in kept.groups):
            remember(entry.path.stem, kept.groups)


@_locked
def _read() -> dict:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict) or data.get("version") != LIBRARY_FORMAT:
        return {}
    people = data.get("people")
    return people if isinstance(people, dict) else {}


@_locked
def _write(people: dict) -> None:
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    # A temporary file of its own, so two writers -- the window and the
    # command line, say -- never share one and leave half of each.
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=".people.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as out:
            out.write(json.dumps({"version": LIBRARY_FORMAT, "people": people}))
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


@_locked
def remember(scan_key: str, groups, video: str = "") -> None:
    """Records a kept scan's named cards, replacing what it said before.

    Called whenever a scan is saved. Best effort: a library that cannot be
    written only means a suggestion missed, never a scan lost.

    Args:
        video: The video's file name, for the People panel to show beside
            the face. A save that does not know it keeps the one an
            earlier save of the same scan recorded.
    """
    try:
        _ensure()
        people = _read()
        known_as = video
        for entry in people.values():
            entry.get("faces", {}).pop(scan_key, None)
            entry.get("pictures", {}).pop(scan_key, None)
            known_as = known_as or entry.get("videos", {}).get(scan_key, "")
            entry.get("videos", {}).pop(scan_key, None)

        named: dict[str, list] = {}
        for group in groups:
            if not group.name:
                continue
            face = _unit(group.representative_embedding)
            space = _space_of(group)
            if face is None or space is None:
                continue
            named.setdefault(f"{space}\n{group.name.casefold()}", []).append(
                (group.name, space, face, group)
            )
        for slot, faces in named.items():
            name, space, _, _ = faces[-1]
            average = _unit(np.mean([f for _, _, f, _ in faces], axis=0))
            entry = people.setdefault(slot, {"name": name, "space": space, "faces": {}})
            entry["name"] = name
            entry["faces"][scan_key] = [round(float(x), 6) for x in average]
            # The biggest card of that name in this video is the face most
            # people would recognise them by.
            largest = max((g for _, _, _, g in faces), key=lambda g: len(g.observations))
            picture = _picture(largest)
            if picture is not None:
                entry.setdefault("pictures", {})[scan_key] = picture
            if known_as:
                entry.setdefault("videos", {})[scan_key] = known_as

        people = _without_empty(people)
        _write(people)
    except OSError:
        pass


def _without_empty(people: dict) -> dict:
    """Drops people with no face left. Their "not them" answers go too,
    because a name that is nobody's cannot be suggested to anybody."""
    return {slot: entry for slot, entry in people.items() if entry.get("faces")}


@_locked
def _fill_in_pictures() -> None:
    """Gives faces saved before pictures were kept a picture, once.

    People named before 1.14 are in the library as vectors only, so the
    People panel would list them faceless until each of their videos
    happened to be saved again. Their kept scans still hold each card's
    face, so the picture is read from there. A scan that is gone, or holds
    no face for that name, is marked with an empty picture so it is not
    looked for on every read.
    """
    from app import scans

    people = _read()
    changed = False
    for entry in people.values():
        pictures = entry.setdefault("pictures", {})
        for key in entry.get("faces", {}):
            if key in pictures:
                continue
            picture = ""
            kept = scans.load(key)
            if kept is not None:
                named = [g for g in kept.groups if g.name and _is(entry, g.name)]
                if named:
                    picture = _picture(max(named, key=lambda g: len(g.observations))) or ""
                if kept.video:
                    entry.setdefault("videos", {}).setdefault(key, kept.video)
            pictures[key] = picture
            changed = True
    if changed:
        _write(people)


@_locked
def known(space: str | None = None) -> list[KnownPerson]:
    """Everyone named so far, in one embedding space or all of them."""
    try:
        _ensure()
        _fill_in_pictures()
    except OSError:
        return []
    entries = list(_read().values())
    # One embedding space has one length of face. A face of another length
    # cannot be compared with a card at all -- it made every live-action
    # suggestion fail, once a test's three-number faces reached a real
    # library -- so it is left out rather than allowed to break the rest.
    lengths: dict[str, Counter] = {}
    for entry in entries:
        for face in entry.get("faces", {}).values():
            lengths.setdefault(entry.get("space"), Counter())[len(face)] += 1
    expected = {key: counts.most_common(1)[0][0] for key, counts in lengths.items()}
    result = []
    for entry in entries:
        if space is not None and entry.get("space") != space:
            continue
        faces = [
            np.asarray(f, dtype=np.float32)
            for f in entry.get("faces", {}).values()
            if len(f) == expected.get(entry.get("space"))
        ]
        if not faces:
            continue
        videos = entry.get("videos", {})
        pictures = entry.get("pictures", {})
        result.append(
            KnownPerson(
                name=entry["name"],
                space=entry["space"],
                faces=np.stack(faces),
                videos=len(faces),
                pictures=tuple(
                    (videos.get(key, ""), picture)
                    for key, picture in pictures.items()
                    if picture and key in entry.get("faces", {})
                ),
                video_names=tuple(videos[key] for key in entry["faces"] if videos.get(key)),
            )
        )
    return sorted(result, key=lambda p: p.name.casefold())


@_locked
def forget(name: str, from_scans: bool = False) -> int:
    """Removes a name and every face saved under it. Returns how many went.

    By default only from the library: a card still carrying the name in a
    kept scan keeps it, and the next time that scan is saved the library
    learns the name again. That is what `people forget` on the command
    line has always done.

    `from_scans` makes it stick, which is what the window wants: the name
    comes off every card in every kept scan it was saved from, so nothing
    teaches it back. The cards stay, unnamed.
    """
    try:
        _ensure()
        # Counted first: unnaming the cards re-indexes their scans, which
        # already takes the person out of the library.
        found = sum(1 for entry in _read().values() if _is(entry, name))
        if from_scans:
            _rename_in_scans(name, None)
        people = _read()
        remaining = {slot: entry for slot, entry in people.items() if not _is(entry, name)}
        if len(remaining) != len(people):
            _write(remaining)
        return found
    except OSError:
        return 0


@_locked
def rename(old: str, new: str) -> int:
    """Calls someone by another name, everywhere they were named.

    If the new name is already somebody's, the two become one: their faces
    are pooled, and every later scan offers the one name. That is the fix
    for one face saved under two names -- "Coach" and "Bald Man" -- which
    until now could only be undone by forgetting one of them.

    The names on the cards are rewritten too, in every kept scan the person
    was named in. The library is an index of those scans (see `remember`),
    so renaming only here would last until one of them was next saved and
    taught it the old name back. Faces whose scan has since been pruned are
    moved by hand, since there is no card left to rename.

    Returns:
        How many videos the person was named in.

    Raises:
        app.faces.edits.EditError: If the new name cannot be used.
    """
    from app.faces.edits import EditError, clean_name

    cleaned = clean_name(new)
    if cleaned is None:
        raise EditError("Give them a name, or use Forget to remove it.")
    _ensure()
    before = [entry for entry in _read().values() if _is(entry, old)]
    if not before:
        return 0
    answered = {key for entry in before for key in entry.get("declined", [])}
    videos = {key for entry in before for key in entry.get("faces", {})}

    _rename_in_scans(old, cleaned)

    # What is left under the old name came from scans that are no longer
    # kept; the saves above re-indexed everything else.
    people = _read()
    for slot in [slot for slot, entry in people.items() if _is(entry, old)]:
        entry = people.pop(slot)
        target = people.setdefault(
            f"{entry['space']}\n{cleaned.casefold()}",
            {"name": cleaned, "space": entry["space"], "faces": {}},
        )
        for field in ("faces", "pictures", "videos"):
            for key, value in entry.get(field, {}).items():
                target.setdefault(field, {}).setdefault(key, value)
    # "Not them" was said about the person, whatever they are called now.
    for entry in people.values():
        if _is(entry, cleaned):
            entry["name"] = cleaned
            entry["declined"] = sorted(set(entry.get("declined", [])) | answered)
    _write(_without_empty(people))
    return len(videos)


def _is(entry: dict, name: str) -> bool:
    return entry.get("name", "").casefold() == name.casefold()


def _rename_in_scans(old: str, new: str | None) -> None:
    """Renames (or, with None, unnames) every card called `old` in the
    kept scans the library says it was named in. Saving each one
    re-indexes it here through `remember`."""
    from dataclasses import replace

    from app import scans

    keys = {
        key
        for entry in _read().values()
        if _is(entry, old)
        for key in entry.get("faces", {})
    }
    for key in sorted(keys):
        kept = scans.load(key)
        if kept is None:
            continue
        changed = False
        for group in kept.groups:
            if group.name and group.name.casefold() == old.casefold():
                group.name = new
                changed = True
        if changed:
            scans.save(key, replace(kept, groups=kept.groups))


@_locked
def decline(name: str, card: str) -> None:
    """Remembers that one card is not this person, across sessions.

    `card` is whatever the caller uses to tell a card apart from one run
    of the app to the next. Kept with the person, so it follows them
    through a rename or a merge and goes when they are forgotten.
    """
    try:
        _ensure()
        people = _read()
        changed = False
        for entry in people.values():
            if _is(entry, name) and card not in entry.setdefault("declined", []):
                entry["declined"].append(card)
                changed = True
        if changed:
            _write(people)
    except OSError:
        pass


@_locked
def declined() -> dict[str, set[str]]:
    """Every "not them", as lowercased name -> the cards it was said of."""
    try:
        _ensure()
    except OSError:
        return {}
    answers: dict[str, set[str]] = {}
    for entry in _read().values():
        if entry.get("declined"):
            answers.setdefault(entry["name"].casefold(), set()).update(entry["declined"])
    return answers


def find(name: str, space: str | None = None) -> KnownPerson | None:
    """Someone by name, as they were saved."""
    wanted = name.casefold()
    return next((p for p in known(space) if p.name.casefold() == wanted), None)


def suggest(
    groups,
    minimum_similarity: float,
    margin: float = DEFAULT_MATCH_MARGIN,
    people: list[KnownPerson] | None = None,
) -> list[Suggestion]:
    """Unnamed cards in one scan that look like somebody named before.

    Args:
        groups: The scan's cards, in gallery order.
        minimum_similarity: The mode's floor.
        people: The library to match against; read from disk when omitted.
    """
    cards = []
    for position, group in enumerate(groups):
        face = _unit(group.representative_embedding)
        if face is not None:
            cards.append((position, face, _space_of(group), group.name))
    if not cards:
        return []
    spaces = {space for _, _, space, _ in cards if space}
    if people is None:
        people = [p for p in known() if p.space in spaces]
    dimension = cards[0][1].shape[0]
    people = [p for p in people if p.faces.shape[1] == dimension]
    # A name already on a card in this scan is not suggested again.
    taken = {name.casefold() for _, _, _, name in cards if name}
    people = [p for p in people if p.name.casefold() not in taken]
    candidates = [(position, face) for position, face, _, name in cards if not name]
    if not people or not candidates:
        return []

    # scores[card, person]: the best of that person's faces against the card.
    faces = np.stack([face for _, face in candidates])
    scores = np.stack([(faces @ p.faces.T).max(axis=1) for p in people], axis=1)

    def clear(values: np.ndarray, best: int) -> bool:
        if values[best] < minimum_similarity:
            return False
        others = np.delete(values, best)
        return not len(others) or values[best] - others.max() >= margin

    found = []
    for person_index, person in enumerate(people):
        card_row = int(np.argmax(scores[:, person_index]))
        if not clear(scores[:, person_index], card_row):
            continue
        if int(np.argmax(scores[card_row])) != person_index or not clear(scores[card_row], person_index):
            continue
        found.append(
            Suggestion(
                card=candidates[card_row][0],
                name=person.name,
                similarity=float(scores[card_row, person_index]),
            )
        )
    return sorted(found, key=lambda s: s.card)



@dataclass(frozen=True)
class Matches:
    """What the people library makes of one scan's cards (#77)."""

    # Cards clear enough to be named without asking.
    named: list[Suggestion]
    # Cards to offer a name to, as "Name?".
    offered: list[Suggestion]


def match(
    groups,
    minimum_similarity: float,
    automatic: float,
    same_person: float,
    margin: float = DEFAULT_MATCH_MARGIN,
    people: list[KnownPerson] | None = None,
    refused: set[tuple[int, str]] = frozenset(),
    small: set[int] = frozenset(),
) -> Matches:
    """Which of a scan's cards are somebody named before, and how sure.

    A card is **named** when it is a named person's best card in the
    whole scan, scores at least `automatic` against them, and no other
    named person -- including anyone already named in this scan -- comes
    within `margin` of it. Unlike `suggest`, it need not beat the person's
    *other* cards: one character is often split over two or three cards
    that all look like them, and the old margin let none of them be
    offered at all.

    Only ever on that best card, judged against every card, named or not,
    and against what the user said before. If the best card carries
    another name, was said not to be them, is closer to a name refused on
    it, or holds tiny faces, nobody is named by this: the person's cards
    are offered instead. Without that, every "no" moved the name to the
    runner-up -- clearing a wrong name put it on the same wrong person's
    other card -- and opening a tab a second time named cards the first
    time had only asked about.

    **Offered** as "Name?":
      - the person's other cards, once their name is on a card here (by
        hand or by this), when they score at least `same_person` and the
        person is clearly theirs -- a split card, one merge from the right
        one;
      - a card of tiny faces that would otherwise have been named, and the
        person's best card besides it;
      - otherwise, what `suggest` would offer.

    Args:
        groups: The scan's cards, in gallery order.
        minimum_similarity: The mode's floor.
        automatic: The mode's `NamingDefaults.automatic`.
        same_person: The mode's `NamingDefaults.same_person`.
        people: The library to match against; read from disk when omitted.
        refused: (card position, casefolded name) pairs said not to be
            them; those are neither named nor offered.
        small: Positions of cards whose faces are too small to name
            without asking. Tiny, blurred faces look alike to the
            animation model: a card of background faces scored 0.983
            against a named character in another episode. They can still
            be offered.
    """
    cards = []
    for position, group in enumerate(groups):
        face = _unit(group.representative_embedding)
        if face is not None:
            cards.append((position, face, _space_of(group), group.name))
    if not cards:
        return Matches([], [])
    spaces = {space for _, _, space, _ in cards if space}
    if people is None:
        people = [p for p in known() if p.space in spaces]
    dimension = cards[0][1].shape[0]
    people = [p for p in people if p.faces.shape[1] == dimension]
    candidates = [(position, face) for position, face, _, name in cards if not name]
    if not people or not candidates:
        return Matches([], [])

    keys = [p.name.casefold() for p in people]
    taken = {name.casefold() for _, _, _, name in cards if name}
    # every[card, person] over all the cards, named or not, as the faces
    # are: where each person looks most like themselves in this scan.
    all_faces = np.stack([face for _, face, _, _ in cards])
    every = np.stack([(all_faces @ p.faces.T).max(axis=1) for p in people], axis=1)
    row_of_card = {}
    for card, (_, _, _, name) in enumerate(cards):
        if not name:
            row_of_card[card] = len(row_of_card)
    unrefused = every[list(row_of_card)]
    # scores[row, person]: the unnamed cards only, without what was refused.
    scores = unrefused.copy()
    for row, (position, _) in enumerate(candidates):
        for column, key in enumerate(keys):
            if (position, key) in refused:
                scores[row, column] = -np.inf

    def clear_of_others(row: int, column: int) -> bool:
        others = np.delete(scores[row], column)
        return not len(others) or scores[row, column] - others.max() >= margin

    named: dict[int, Suggestion] = {}
    # Would have been named but for their size: asked about instead.
    held: dict[int, Suggestion] = {}
    for column, person in enumerate(people):
        if keys[column] in taken:
            continue
        row = row_of_card.get(int(np.argmax(every[:, column])))
        if row is None:
            # Their best card carries somebody else's name.
            continue
        position = candidates[row][0]
        if (position, keys[column]) in refused:
            continue
        value = unrefused[row, column]
        if value < automatic or int(np.argmax(unrefused[row])) != column:
            continue
        # A name refused on this card still counts as close: once "Sammy"
        # is taken off a card, "Sam" -- the same face under another
        # name -- is not put on it in its place.
        others = np.delete(unrefused[row], column)
        if len(others) and value - others.max() < margin:
            continue
        found = Suggestion(position, person.name, float(value))
        if position in small:
            held[row] = found
        else:
            named[row] = found

    on_a_card = taken | {s.name.casefold() for s in named.values()}
    offered: dict[int, Suggestion] = dict(held)
    for row in range(len(candidates)):
        if row in named or row in offered:
            continue
        column = int(np.argmax(scores[row]))
        if keys[column] in on_a_card and scores[row, column] >= max(same_person, minimum_similarity):
            if clear_of_others(row, column):
                offered[row] = Suggestion(candidates[row][0], people[column].name, float(scores[row, column]))

    # The rest as `suggest` has it, among the names on no card yet.
    rest = [i for i, key in enumerate(keys) if key not in on_a_card]
    open_rows = [row for row in range(len(candidates)) if row not in named and row not in offered]
    if rest and open_rows:
        sub = scores[np.ix_(open_rows, rest)]

        def clear(values: np.ndarray, best: int) -> bool:
            if values[best] < minimum_similarity:
                return False
            others = np.delete(values, best)
            return not len(others) or values[best] - others.max() >= margin

        for j, column in enumerate(rest):
            i = int(np.argmax(sub[:, j]))
            if not clear(sub[:, j], i):
                continue
            row = open_rows[i]
            # The card's side against everyone, named here or not: a card
            # that looks more like someone on another card is not offered
            # a third name.
            if int(np.argmax(scores[row])) != column or not clear_of_others(row, column):
                continue
            offered[row] = Suggestion(candidates[row][0], people[column].name, float(scores[row, column]))

    by_card = lambda found: sorted(found.values(), key=lambda s: s.card)
    return Matches(by_card(named), by_card(offered))
