import unittest

from robotcode.teach.bus import PING, PRESENT_POSITION, READ, BusError, FeetechBus, SimulatedChain, packet


class BusTest(unittest.TestCase):
    def test_packets_match_the_protocol(self):
        self.assertEqual(packet(1, PING), bytes.fromhex("ffff010201fb"))
        self.assertEqual(packet(1, READ, bytes(PRESENT_POSITION)), bytes.fromhex("ffff0104023802be"))

    def test_noisy_wire_never_gives_a_wrong_angle(self):
        truth = {i: 400 * i + 0.3 for i in range(1, 6)}
        bus = FeetechBus(SimulatedChain(truth, position=truth.get, drop=0.1, corrupt=0.1), retries=8)
        got = [bus.positions(truth) for _ in range(300)]
        self.assertTrue(all(v == round(truth[i]) for answer in got for i, v in answer.items()))
        answered = sum(len(a) for a in got) / 1500
        self.assertTrue(0.7 < answered < 0.95, answered)
        self.assertEqual(bus.read(3, *PRESENT_POSITION), 1200)

    def test_change_id_and_faults(self):
        chain = SimulatedChain([1, 2])
        bus = FeetechBus(chain)
        with self.assertRaisesRegex(BusError, "already used"):
            bus.set_id(1, 2)
        bus.set_id(1, 7)
        self.assertEqual(bus.scan(), [2, 7])
        self.assertEqual(bus.health(7), {"voltage": 5.0, "temperature": 30})
        bus.torque([2, 7], True)
        self.assertTrue(chain.torque_on(7))
        with self.assertRaisesRegex(BusError, "servo 9"):
            bus.read(9, *PRESENT_POSITION)


if __name__ == "__main__":
    unittest.main()
