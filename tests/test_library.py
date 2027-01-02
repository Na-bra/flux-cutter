"""The people library: names remembered across every video.

Faces here are unit vectors chosen so the scores are known; the floor is
live action's 0.35 and the margin the batch rule's 0.05.
"""

import numpy as np
import pytest

from app import scans
from app.faces import library
from app.faces.detector import BoundingBox, FaceDetection
from app.faces.grouper import FaceIdentityGroup, FaceObservation
from app.faces.library import KnownPerson, known, suggest
from app.scans import CachedScan

SPACE = "arcface-w600k-r50"
FLOOR = 0.35


def face(*values):
    vector = np.asarray(values, dtype=np.float32)
    return vector / np.linalg.norm(vector)


def card(vector, name=None, space=SPACE, group_id=0):
    vector = np.asarray(vector, dtype=np.float32)
    observation = FaceObservation(
        embedding=vector,
        detection=FaceDetection(box=BoundingBox(0, 0, 10, 10), confidence=0.9),
        face_crop=None,
        source_timestamp=0.0, embedding_space=space,
    )
    return FaceIdentityGroup(
        group_id=group_id, observations=[observation],
        representative_embedding=vector, name=name,
    )


A, B, C = face(1, 0, 0, 0), face(0, 1, 0, 0), face(0, 0, 1, 0)


# ------------------------------------------------------------ remembering


def test_a_named_card_is_remembered_under_its_name():
    library.remember("scan-1", [card(A, "Jamie Lee"), card(B)])

    people = known()
    assert [p.name for p in people] == ["Jamie Lee"]
    assert people[0].videos == 1
    np.testing.assert_allclose(people[0].faces[0], A, atol=1e-5)


def test_one_face_is_kept_per_video_named_in():
    library.remember("scan-1", [card(A, "Jamie")])
    library.remember("scan-2", [card(face(1, 0.2, 0, 0), "jamie")])

    jamie = library.find("JAMIE")
    assert jamie.videos == 2
    assert jamie.faces.shape == (2, 4)


def test_renaming_moves_the_face_and_clearing_forgets_it():
    library.remember("scan-1", [card(A, "Jamie")])
    library.remember("scan-1", [card(A, "Sam")])
    assert [p.name for p in known()] == ["Sam"]

    library.remember("scan-1", [card(A)])
    assert known() == []


def test_a_scan_pruned_away_still_taught_the_library():
    """Faces outlive the scan they came from; only renaming removes them."""
    library.remember("scan-1", [card(A, "Jamie")])
    library.remember("scan-2", [card(B)])

    assert library.find("Jamie") is not None


def test_saving_a_scan_updates_the_library():
    """Naming reaches the library through the scan, with nothing of its own."""
    scans.save("key-1", CachedScan(groups=[card(A, "Jamie", group_id=1)], frame_count=1))

    assert library.find("Jamie") is not None


def test_names_given_before_the_library_existed_are_found():
    scans.save("old", CachedScan(groups=[card(A, "Jamie", group_id=1)], frame_count=1))
    library._path().unlink()

    assert library.find("Jamie") is not None


def test_a_damaged_library_is_ignored_not_fatal():
    library.library_dir().mkdir(parents=True, exist_ok=True)
    library._path().write_text("{not json")

    assert known() == []
    library.remember("scan-1", [card(A, "Jamie")])
    assert library.find("Jamie") is not None


# ----------------------------------------------------------- suggesting


def person(name, *faces):
    return KnownPerson(name=name, space=SPACE, faces=np.stack(faces), videos=len(faces))


def test_a_card_that_looks_like_someone_named_is_suggested():
    found = suggest([card(B), card(face(1, 0.1, 0, 0))], FLOOR, people=[person("Jamie", A)])

    assert [(s.card, s.name) for s in found] == [(1, "Jamie")]
    assert found[0].similarity > 0.99


def test_nothing_is_suggested_for_strangers():
    assert suggest([card(B), card(C)], FLOOR, people=[person("Jamie", A)]) == []


def test_two_cards_equally_like_someone_get_no_suggestion():
    """Which of them is Jamie is a question, not a guess."""
    groups = [card(face(1, 0.1, 0, 0)), card(face(1, 0, 0.1, 0))]
    assert suggest(groups, FLOOR, people=[person("Jamie", A)]) == []


def test_a_card_equally_like_two_people_gets_no_suggestion():
    groups = [card(face(1, 1, 0, 0))]
    assert suggest(groups, FLOOR, people=[person("Jamie", A), person("Sam", B)]) == []


def test_any_face_the_person_was_seen_with_can_match():
    """Kept per video so a changed look still matches the episode it was in."""
    later_look = face(0, 0, 1, 0.1)
    found = suggest([card(later_look)], FLOOR, people=[person("Jamie", A, C)])

    assert [s.name for s in found] == ["Jamie"]


def test_a_name_already_on_a_card_here_is_not_suggested_again():
    groups = [card(A, "Jamie"), card(face(1, 0.1, 0, 0))]
    assert suggest(groups, FLOOR, people=[person("Jamie", A)]) == []


def test_named_cards_are_not_given_suggestions():
    assert suggest([card(A, "Someone else")], FLOOR, people=[person("Jamie", A)]) == []


def test_people_from_another_mode_are_never_suggested():
    library.remember("scan-1", [card(A, "Jamie", space="ccip")])
    assert suggest([card(A)], FLOOR) == []


def test_forgetting_removes_a_name_and_its_faces():
    library.remember("scan-1", [card(A, "Jamie"), card(B, "Sam")])

    assert library.forget("jamie") == 1
    assert [p.name for p in known()] == ["Sam"]
    assert library.forget("nobody") == 0


def test_the_people_command_lists_and_forgets(monkeypatch, capsys):
    import sys
    from app import __main__ as cli

    library.remember("scan-1", [card(A, "Jamie Lee")])

    monkeypatch.setattr(sys, "argv", ["app", "people"])
    cli.main()
    assert "Jamie Lee" in capsys.readouterr().out

    monkeypatch.setattr(sys, "argv", ["app", "people", "forget", "Jamie Lee"])
    cli.main()
    assert "Forgot Jamie Lee." in capsys.readouterr().out
    assert known() == []


# ------------------------------------------------- looking after the names
#
# LIB-1. The library could only be seen and tidied from the command line,
# and one face ended up saved as both "Coach" and "Bald Man" with no way
# to make them one person but to forget one.


def pictured(vector, name, group_id=0, colour=(200, 120, 90)):
    """A card whose representative carries a face crop, as a real scan's does."""
    group = card(vector, name, group_id=group_id)
    crop = np.zeros((40, 32, 3), dtype=np.uint8)
    crop[:] = colour
    from dataclasses import replace

    # One of the card's own observations, as a real scan's representative
    # is: a kept scan saves the crop only for an observation it holds.
    observation = replace(group.observations[0], face_crop=crop)
    group.observations[0] = observation
    group.representative_observation = observation
    return group


def kept(key, *groups, video=""):
    scans.save(key, CachedScan(groups=list(groups), frame_count=1, video=video))


def test_each_face_comes_with_its_picture_and_its_video():
    kept("s1", pictured(A, "Jamie"), video="s01e01.mp4")
    kept("s2", pictured(face(1, 0.1, 0, 0), "Jamie"), video="s01e02.mp4")

    jamie = library.find("Jamie")
    assert [video for video, _ in jamie.pictures] == ["s01e01.mp4", "s01e02.mp4"]
    assert jamie.video_names == ("s01e01.mp4", "s01e02.mp4")
    import base64

    assert base64.b64decode(jamie.pictures[0][1])[:2] == b"\xff\xd8"  # a JPEG


def test_a_save_that_does_not_know_the_video_keeps_the_name_it_had():
    """An edit to a scan kept before video names were recorded fills it in
    once; later saves that pass nothing must not blank it again."""
    kept("s1", pictured(A, "Jamie"), video="s01e01.mp4")
    library.remember("s1", [pictured(A, "Jamie")])

    assert library.find("Jamie").video_names == ("s01e01.mp4",)


def test_renaming_renames_the_cards_so_it_lasts():
    kept("s1", pictured(A, "Coach"), pictured(B, "Sam", group_id=1), video="e1.mp4")

    assert library.rename("Coach", "Mr Hale") == 1

    assert [p.name for p in known()] == ["Mr Hale", "Sam"]
    names = [g.name for g in scans.load("s1").groups]
    assert "Mr Hale" in names and "Coach" not in names
    # Saving the scan again teaches nothing old back.
    kept("s1", *scans.load("s1").groups, video="e1.mp4")
    assert library.find("Coach") is None


def test_two_names_for_one_face_become_one_person():
    """The case this was built for, and its done-when: after the merge every
    later scan is offered the one name."""
    kept("s1", pictured(A, "Coach"), video="e1.mp4")
    kept("s2", pictured(face(1, 0.05, 0, 0), "Bald Man"), video="e2.mp4")

    library.rename("Coach", "Bald Man")

    assert [p.name for p in known()] == ["Bald Man"]
    assert library.find("Bald Man").videos == 2
    offered = suggest([card(face(1, 0.02, 0, 0))], FLOOR)
    assert [s.name for s in offered] == ["Bald Man"]


def test_a_face_whose_scan_is_gone_still_moves_with_the_name():
    library.remember("pruned", [card(A, "Coach")], video="old.mp4")

    library.rename("Coach", "Mr Hale")

    assert library.find("Mr Hale").video_names == ("old.mp4",)
    assert library.find("Coach") is None


def test_a_rename_needs_a_usable_name():
    from app.faces.edits import EditError

    kept("s1", pictured(A, "Coach"))
    with pytest.raises(EditError):
        library.rename("Coach", "   ")
    with pytest.raises(EditError):
        library.rename("Coach", "x" * 200)
    assert library.find("Coach") is not None


def test_forgetting_from_the_scans_takes_the_name_off_the_cards():
    kept("s1", pictured(A, "Coach"), pictured(B, "Sam", group_id=1))

    assert library.forget("Coach", from_scans=True) == 1

    assert [g.name for g in scans.load("s1").groups].count("Coach") == 0
    kept("s1", *scans.load("s1").groups)
    assert library.find("Coach") is None
    assert library.find("Sam") is not None


def test_forgetting_only_the_library_is_what_the_command_line_does():
    kept("s1", pictured(A, "Coach"))

    library.forget("Coach")

    assert library.find("Coach") is None
    assert [g.name for g in scans.load("s1").groups] == ["Coach"]


def test_not_them_is_kept_and_follows_the_person_through_a_rename():
    kept("s1", pictured(A, "Coach"))

    library.decline("Coach", "e2.mp4|10.0|40")
    assert library.declined() == {"coach": {"e2.mp4|10.0|40"}}

    library.rename("Coach", "Bald Man")
    assert library.declined() == {"bald man": {"e2.mp4|10.0|40"}}

    library.forget("Bald Man", from_scans=True)
    assert library.declined() == {}


def test_people_named_before_pictures_were_kept_get_one_from_their_scan():
    """Faceless in the panel otherwise, until each video was saved again."""
    kept("s1", pictured(A, "Henry"))
    people = library._read()
    for entry in people.values():
        entry.pop("pictures", None)
    library._write(people)

    henry = library.find("Henry")

    assert len(henry.pictures) == 1


def test_a_face_whose_scan_is_gone_is_looked_for_once():
    library.remember("pruned", [card(A, "Henry")])
    loads = []
    real = scans.load
    import unittest.mock as mock

    with mock.patch.object(scans, "load", lambda key: loads.append(key) or real(key)):
        library.known()
        library.known()

    assert loads == ["pruned"]
    assert library.find("Henry").pictures == ()


# ------------------------------------------------- naming without asking (#77)
#
# Live action's cut-offs: named at 0.60, a split card offered from the
# floor. face(1, 0.3, 0, 0) scores 0.958 against A, face(1, 1.5, 0, 0) 0.555.

AUTOMATIC, SAME_PERSON = 0.60, 0.35


def matched(groups, people, **options):
    return library.match(groups, FLOOR, AUTOMATIC, SAME_PERSON, people=people, **options)


def test_a_character_split_over_two_cards_is_named_on_the_best_one():
    """The bug: both cards look like Jamie, so the old rule offered neither."""
    groups = [card(A), card(face(1, 0.3, 0, 0))]
    people = [person("Jamie", A)]
    assert suggest(groups, FLOOR, people=people) == []

    found = matched(groups, people)

    assert [(s.card, s.name) for s in found.named] == [(0, "Jamie")]
    assert [(s.card, s.name) for s in found.offered] == [(1, "Jamie")]


def test_everyone_clear_is_named_at_once():
    found = matched([card(B), card(A)], [person("Jamie", A), person("Sam", B)])

    assert [(s.card, s.name) for s in found.named] == [(0, "Sam"), (1, "Jamie")]
    assert found.offered == []


def test_a_looser_match_is_only_offered():
    found = matched([card(face(1, 1.5, 0, 0))], [person("Jamie", A)])

    assert found.named == []
    assert [(s.card, s.name) for s in found.offered] == [(0, "Jamie")]


def test_a_card_two_named_people_both_fit_is_neither_named_nor_offered():
    found = matched([card(A)], [person("Jamie", A), person("Sam", face(1, 0.1, 0, 0))])

    assert found.named == [] and found.offered == []


def test_someone_not_in_the_video_names_nobody():
    found = matched([card(C), card(B)], [person("Jamie", A)])

    assert found.named == [] and found.offered == []


def test_a_name_said_not_to_be_them_stays_off_that_card():
    found = matched([card(A)], [person("Jamie", A)], refused={(0, "jamie")})

    assert found.named == [] and found.offered == []


def test_a_card_of_tiny_faces_is_offered_rather_than_named():
    found = matched([card(A)], [person("Jamie", A)], small={0})

    assert found.named == []
    assert [(s.card, s.name) for s in found.offered] == [(0, "Jamie")]


def test_a_name_already_on_a_card_is_offered_on_their_other_cards():
    found = matched([card(A, "Jamie"), card(face(1, 0.3, 0, 0))], [person("Jamie", A)])

    assert found.named == []
    assert [(s.card, s.name) for s in found.offered] == [(1, "Jamie")]


def test_a_card_more_like_someone_named_here_is_not_offered_another_name():
    """Sam is on a card already, and this one looks more like Sam than Jamie."""
    groups = [card(B, "Sam"), card(face(0.6, 1, 0, 0))]

    found = matched(groups, [person("Jamie", A), person("Sam", B)])

    assert [(s.card, s.name) for s in found.offered] == [(1, "Sam")]


def test_a_face_of_the_wrong_length_is_left_out_not_fatal():
    """Three-number faces from a test once reached a real library, and every
    live-action suggestion failed on them. Now they are skipped."""
    library.remember("scan-1", [card(A, "Jamie")])
    library.remember("scan-2", [card(B, "Sam")])
    stray = library._read()
    stray["arcface-w600k-r50\nstray"] = {"name": "Stray", "space": SPACE, "faces": {"x": [1.0, 0.0, 0.0]}}
    library._write(stray)

    assert [p.name for p in known()] == ["Jamie", "Sam"]
    found = suggest([card(face(1, 0.05, 0, 0))], FLOOR)
    assert [s.name for s in found] == ["Jamie"]


def test_a_card_of_tiny_faces_does_not_hold_back_the_person_s_real_card():
    """The tiny card is their best match, so it used to decide: neither card
    was named, and often neither was even offered. Both ask now."""
    found = matched([card(A), card(face(1, 0.3, 0, 0))], [person("Jamie", A)], small={0})

    assert found.named == []
    assert [(s.card, s.name) for s in found.offered] == [(0, "Jamie"), (1, "Jamie")]


def test_clearing_a_name_does_not_move_it_to_their_other_card():
    """A wrong name cleared on the best card went, by itself, onto the same
    wrong person's next card. It is only asked about there."""
    groups = [card(A), card(face(1, 0.3, 0, 0))]

    found = matched(groups, [person("Jamie", A)], refused={(0, "jamie")})

    assert found.named == []
    assert [(s.card, s.name) for s in found.offered] == [(1, "Jamie")]


def test_opening_a_scan_again_names_nobody_new():
    """Jamie is named on a card Sam also fits. Sam's best card is that one,
    so his runner-up is asked about -- then and on every later look, now
    that the card Sam lost is no longer left out as already named."""
    people = [person("Jamie", A), person("Sam", B)]
    shared = face(0.75, 0.65, np.sqrt(1 - 0.75**2 - 0.65**2), 0)
    his = face(0.37, 0.62, np.sqrt(1 - 0.37**2 - 0.62**2), 0)

    first = matched([card(shared), card(his)], people)
    again = matched([card(shared, "Jamie"), card(his)], people)

    assert [(s.card, s.name) for s in first.named] == [(0, "Jamie")]
    assert [(s.card, s.name) for s in first.offered] == [(1, "Sam")]
    assert again.named == []
    assert [(s.card, s.name) for s in again.offered] == [(1, "Sam")]


def test_a_name_cleared_is_not_replaced_by_another_name_for_the_same_face():
    """Sam and Sammy: one face under two names. Clearing Sammy must not put
    Sam on by itself; it can ask."""
    people = [person("Sammy", A), person("Sam", face(1, 0.3, 0, 0))]

    found = matched([card(A)], people, refused={(0, "sammy")})

    assert found.named == []
    assert [(s.card, s.name) for s in found.offered] == [(0, "Sam")]


def test_saves_from_two_threads_at_once_lose_nothing():
    """A scan arriving on the queue's thread and a "not them" on the page's
    both read the library, change it and write it back; one used to lose."""
    import threading

    library.remember("scan-0", [card(A, "Jamie")])
    threads = [
        threading.Thread(target=library.decline, args=("Jamie", f"card-{i}")) for i in range(20)
    ] + [
        threading.Thread(target=library.remember, args=(f"scan-{i}", [card(B, "Sam")]))
        for i in range(1, 21)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    people = library._read()
    assert set(people[f"{SPACE}\njamie"]["declined"]) == {f"card-{i}" for i in range(20)}
    assert len(people[f"{SPACE}\nsam"]["faces"]) == 20
