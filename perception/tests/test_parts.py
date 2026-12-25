"""Skin and the clothes the user came in, told apart by colour (parts.py), on a drawn figure."""
import os
import sys
import unittest

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from parts import ARM, EDGE, OTHER, SKIN, WORN, Parts

W, H = 480, 270
SKIN_BGR, SHIRT_BGR, WALL_BGR, HAIR_BGR = (70, 95, 150), (225, 215, 210), (205, 210, 212), (25, 25, 28)


def figure(shirt=SHIRT_BGR, lean=False):
    """Someone in a pale T-shirt before a pale wall, the left arm out. (image, person mask, uv, vis)"""
    uv = np.zeros((33, 2))
    up = 40 if lean else 0
    uv[[11, 12]] = (280, 100), (200, 100)
    uv[[23, 24]] = (265, 220), (215, 220)
    uv[[13, 15, 19, 17, 21]] = (330, 105), (380, 105), (396, 105), (396, 108), (390, 100)
    uv[[14, 16, 20, 18, 22]] = (192, 150), (190, 195), (190, 208), (188, 208), (194, 204)
    uv[[0, 2, 5, 9, 10, 7, 8]] = (240, 50), (248, 42), (232, 42), (246, 62), (234, 62), (258, 48), (222, 48)
    uv[:11, 1] += up
    img = np.full((H, W, 3), WALL_BGR, np.uint8)
    person = np.zeros((H, W), np.uint8)
    for im, col, grow in ((img, None, 0), (person, 255, 3)):
        c = lambda x: x if col is None else col
        cv2.line(im, (280, 105), (398, 105), c(SKIN_BGR), 16 + 2 * grow)
        cv2.line(im, (200, 105), (190, 208), c(SKIN_BGR), 16 + 2 * grow)
        cv2.rectangle(im, (200, 95), (280, 225), c(shirt), -1)
        cv2.line(im, (280, 105), (305, 105), c(shirt), 24)
        cv2.rectangle(im, (228, 70 + up), (252, 96), c(SKIN_BGR), -1)
        cv2.ellipse(im, (240, 42 + up), (20 + grow, 30 + grow), 0, 0, 360, c(HAIR_BGR), -1)
        cv2.ellipse(im, (240, 50 + up), (17, 24), 0, 0, 360, c(SKIN_BGR), -1)
    return img, person, uv, np.ones(33)


class PartsTests(unittest.TestCase):
    def test_skin_and_shirt(self):
        img, person, uv, vis = figure()
        got = Parts()(0.0, img, person, uv, vis)
        self.assertEqual(got[105, 330], ARM)
        self.assertEqual(got[105, 390], SKIN)
        self.assertEqual(got[50, 240], ARM)                  # (the face: skin that is no hand's)
        self.assertEqual(got[160, 240], WORN)
        self.assertTrue((got[person == 0] < 128).all())

    def test_a_hand_on_the_other_arm_is_told_from_it(self):
        img, person, uv, vis = figure()
        uv[[14, 16, 20, 18, 22]] = (230, 170), (300, 120), (318, 107), (322, 112), (312, 100)      # the right hand on the left upper arm
        for im, c in ((img, SKIN_BGR), (person, 255)):
            cv2.polylines(im, [np.int32([[200, 105], [230, 170], [300, 120], [325, 102]])], False, c, 14)
        got = Parts()(0.0, img, person, uv, vis)
        self.assertEqual(got[107, 316], SKIN)
        self.assertEqual(got[158, 247], ARM)

    def test_a_found_hand_is_cut_out_by_its_own_points(self):
        # the pose model has the right hand 25 px from where it is, over the other arm
        img, person, uv, vis = figure()
        uv[[14, 16, 20, 18, 22]] = (230, 170), (300, 120), (318, 107), (322, 112), (312, 100)
        for im, c in ((img, SKIN_BGR), (person, 255)):
            cv2.polylines(im, [np.int32([[200, 105], [230, 170], [300, 120], [325, 102]])], False, c, 14)
        hand = np.zeros((21, 2))
        for f in range(5):
            for k in range(4):
                hand[1 + 4 * f + k] = (304 + 7 * k, 117 - 5 * k + 2 * (f - 2))
        hand[0] = (298, 121)
        got = Parts()(0.0, img, person, uv + (0, 0), vis, {"right": hand})
        self.assertEqual(got[107, 318], SKIN)
        self.assertEqual(got[158, 247], ARM)
        self.assertEqual(got[107, 345], ARM)                 # the arm it is laid on, past the fingers

    def test_skin_along_a_sleeves_hem_is_the_arms_and_not_a_fingers(self):
        img, person, uv, vis = figure()
        cv2.rectangle(img, (281, 90), (374, 108), SHIRT_BGR, -1)     # a sleeve with 5 px of the arm showing under it
        hand = np.zeros((21, 2))                                     # the other hand, found, big and far from there
        for f in range(5):
            for k in range(4):
                hand[1 + 4 * f + k] = (182 + 4 * f, 214 + 8 * k)
        hand[0] = (190, 180)
        got = Parts()(0.0, img, person, uv, vis, {"right": hand, "left": hand + (210, -90)})
        self.assertEqual(got[111, 330], ARM)

    def side_on(self, wrist_y, hands=None):
        """Side on, an arm hanging down over the torso as far as y = 200, the pose model's wrist at wrist_y."""
        img, person, uv, vis = figure()
        p = Parts()
        p(0.0, img, person, uv, vis)
        uv[[11, 23]], uv[[12, 24]] = ((245, 100), (242, 220)), ((235, 100), (238, 220))
        uv[[13, 15, 19, 17, 21]] = (380, 105)
        uv[[14, 16, 20, 18, 22]] = (240, 145), (240, wrist_y), (240, wrist_y + 12), (238, wrist_y + 12), (243, wrist_y + 8)
        cv2.line(img, (240, 110), (240, 192), SKIN_BGR, 16)
        return p(0.03, img, person, uv, vis, hands)

    def test_a_scrap_of_a_hand_past_the_wrist_is_the_arms(self):
        self.assertEqual(self.side_on(195)[193, 240], ARM)       # the wrist is at the knuckles
        self.assertEqual(self.side_on(168)[185, 240], SKIN)      # a whole hand past it
        once = np.stack([np.linspace(234, 246, 21), np.linspace(180, 196, 21)], axis=1)
        self.assertEqual(self.side_on(195, {"right": once})[193, 240], ARM)      # and seen in one picture only

    def test_a_sleeve_cut_off_by_a_hand_is_still_the_shirt(self):
        img, person, uv, vis = figure()
        for im, c in ((img, SHIRT_BGR), (person, 255)):
            cv2.line(im, (280, 105), (320, 105), c, 24)
        cv2.line(img, (284, 90), (284, 120), SKIN_BGR, 12)   # laid over the shoulder, between the sleeve and the front
        got = Parts()(0.0, img, person, uv, vis)
        self.assertEqual(got[105, 303], WORN)

    def test_the_wall_round_a_hand_is_not_a_shirt(self):
        # the mask is a few pixels too wide: round the bare arm that takes in the wall, as pale as the shirt
        img, person, uv, vis = figure()
        got = Parts()(0.0, img, person, uv, vis)
        self.assertGreater((got[:, 330:] == EDGE).sum(), 50)
        self.assertEqual((got[:, 330:] == WORN).sum(), 0)

    def test_the_wall_along_a_shoulder_is_not_skin(self):
        # the mask is a few pixels too wide there as well, and a pale wall in warm light is not far from skin's colour
        img, person, uv, vis = figure()
        cv2.rectangle(img, (256, 89), (290, 94), (155, 190, 252), -1)
        cv2.rectangle(person, (256, 89), (290, 94), 255, -1)
        got = Parts()(0.0, img, person, uv, vis)
        self.assertEqual(np.isin(got[89:95, 262:286], (SKIN, ARM)).sum(), 0)
        self.assertEqual(got[105, 330], ARM)

    def test_an_arm_across_the_torso_in_profile_keeps_the_shirt_apart(self):
        img, person, uv, vis = figure()
        p = Parts()
        p(0.0, img, person, uv, vis)
        uv[[11, 23]], uv[[12, 24]] = ((245, 100), (242, 220)), ((235, 100), (238, 220))
        cv2.line(img, (240, 100), (240, 215), SKIN_BGR, 50)           # (wide enough to hide the middle of it)
        for i in range(60):
            got = p(0.1 + i / 30, img, person, uv, vis)
        self.assertIsNotNone(got)
        self.assertEqual(got[160, 240], ARM)
        self.assertEqual(got[160, 272], WORN)

    def test_shirt_cut_off_by_an_arm_is_still_the_shirt(self):
        img, person, uv, vis = figure()
        cv2.line(img, (190, 180), (250, 240), SKIN_BGR, 14)           # across the corner of the hem
        got = Parts()(0.0, img, person, uv, vis)
        self.assertEqual(got[218, 206], WORN)

    def test_dark_trousers_tinted_by_a_hand_are_not_the_hand(self):
        img, person, uv, vis = figure()
        cv2.rectangle(img, (205, 226), (275, 262), (16, 18, 20), -1)
        cv2.rectangle(person, (205, 226), (275, 262), 255, -1)
        cv2.circle(img, (240, 245), 9, tuple(int(0.3 * c) for c in SKIN_BGR), -1)       # the hand's colour, but dark
        cv2.circle(img, (240, 245), 5, SKIN_BGR, -1)
        got = Parts()(0.0, img, person, uv, vis)
        self.assertEqual(got[245, 247], OTHER)

    def test_a_dark_belt_below_the_hem_is_not_a_hand(self):
        img, person, uv, vis = figure()
        cv2.rectangle(img, (205, 226), (275, 262), (16, 18, 20), -1)
        cv2.rectangle(person, (205, 226), (275, 262), 255, -1)
        cv2.rectangle(img, (212, 226), (268, 231), tuple(int(0.35 * c) for c in SKIN_BGR), -1)
        got = Parts()(0.0, img, person, uv, vis)
        self.assertEqual(np.isin(got[226:235, 212:268], (SKIN, ARM)).sum(), 0)

    def test_nothing_told_apart_when_the_shirt_is_the_colour_of_skin(self):
        img, person, uv, vis = figure(shirt=SKIN_BGR)
        self.assertIsNone(Parts()(0.0, img, person, uv, vis))

    def test_nothing_before_the_face_is_seen(self):
        img, person, uv, vis = figure()
        vis[0] = 0.1
        p = Parts()
        self.assertIsNone(p(0.0, img, person, uv, vis))
        vis[0] = 1.0
        self.assertIsNotNone(p(0.1, img, person, uv, vis))


if __name__ == "__main__":
    unittest.main()
