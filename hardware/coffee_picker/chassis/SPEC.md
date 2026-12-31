# Terrain chassis: frozen interfaces (mm, kg, N, degrees). Every piece must fit these numbers; do not change them, report conflicts.
Purpose: 4-wheel-leg base for a coffee harvester on steep, uneven, soft ground with narrow paths. Independent suspension, active body levelling, 4 driven and 4 steered wheels. No picking arm yet, only a payload deck. Low centre of gravity comes first.
## Layout
- Four equal corners. Everything below is the FRONT LEFT corner; right = mirror in y, rear = mirror in x (except the spring lanes, see below).
- Longitudinal double control arms (parallelogram running ALONG the body, front legs lead, rear legs trail). Reason: at 680 track, lateral wishbones are only about 165 long and give about 190 of wheel travel; 420 is needed. The parallelogram keeps the steering axis upright.
- Track 680 (wheel centre y = 340), wheelbase 880 at mid travel (wheel centre x = 440), overall about 1290 x 790.
- Wheel: tyre 4.00-8, radius 205, width 110. Steering axis vertical through the wheel centre (zero scrub), +-45 deg.
## Frames (x forward, y left, z up)
- BODY: origin at the body centre, z = 0 at the lower arm pivot axis.
- LOWER_ARM: origin at body pivot P1 = BODY (30, 340, 0), pivot axis y, arm points to +x, length 350 to the outer pivot. Angle q > 0 = wheel up relative to the body.
- UPPER_ARM: same, origin P2 = BODY (30, 340, 110), length 350, parallel to the lower arm.
- HOUSING: origin at the lower arm's outer pivot, never tilts. Upper arm's outer pivot at (0, 0, 110). Steering axis at x = 60, y = 0. Wheel centre at (60, 0, -265).
- STEER: origin at the wheel centre, turns about z with the steering. WHEEL: same origin, spins about y.
- Rear corners: pivots at x = -30.
## Travel
- Wheel travel relative to the body +-210 (q = +-36.9 deg, mechanical stops). Active (levelling) 300: static wheel position from -174 to +126. Passive about each set point: 84 bump, 36 droop.
- Low driving height: static wheel position +126, P1 is 344 above ground, body underside (BODY z = -194) 150 above ground. High: P1 at 644, clearance 450.
- Wheel centre height in BODY = 350*sin(q) - 265; wheel centre x = 30 + 350*cos(q) + 60.
## Spring lanes (inside the central tunnel, so the actuators stay low and see no side load)
- The lower arm is keyed to a torque shaft (tube 40x4, axis = P1 axis) that runs inboard to y = 20 and carries a lever of radius 120 in the plane y = 40.
- FRONT legs: lever points DOWN at q = 0; its end is at BODY (30 + 120*sin q, 40, -120*cos q). Coilover runs forward to a slider at z = -120.
- REAR legs: lever points UP at q = 0; its end is at BODY (-30 + 120*sin q, 40, +120*cos q). Coilover also runs forward to a slider at z = +120. So front and rear lanes lie on two levels, both to the front of their lever.
- Coilover: 220 eye to eye free, stroke 45, outside diameter <= 62, centre line y = 40, eyes for M10 pins.
- Slider: runs along x on one HGR15 rail, takes the coilover eye at y = 40 and the actuator rod eye at y = 105. Front slider x from 175 (body high) to 278 (body low); rear slider x from 115 to 218.
- Linear actuator beside the coilover, axis y = 105, body diameter <= 64, stroke 110 used (order 150), pin to pin 300 retracted, rear pin fixed to the frame at slider_min_x - 300. The spring always pushes the slider forward, so the actuator is pulled (no buckling). Retracting lifts the body.
- Motion ratio 120/350 = 0.343. Wheel rate 8.2 N/mm at 140 kg sprung mass, coil about 70 N/mm. Actuator: 48 V, 4 kN pull, >= 9 kN static holding, self-locking, encoder.
## Body envelopes (BODY frame)
- Tunnel frame: |y| <= 150 for |x| <= 230, |y| <= 125 for 230 < |x| <= 300, z from -194 to +165.
- Battery pods: one per side, |x| <= 150, y 155..280, z -194..-25, one 51.2 V 20 Ah LiFePO4 each (about 10 kg).
- Electronics bay: x -290..-135, |y| <= 120, z -185..-40 (lower level, behind the front lanes).
- Pivot towers: |x| <= 75, y 150..395, z -30..150, carry P1, P2 and the outer shaft bearings (y 285..395 is the arm plane: arms are 100 wide, y 290..390).
- Payload deck: top at z = +175, 560 x 300, hole grid M8 at 80 x 80.
- Kept free: vertical cylinder of radius 225 around every steering axis from x = 370 to 440, from the ground up to HOUSING z = -45.
## Corner module
- Gear motor + fail-safe brake: on the wheel axis, inboard of the tyre, reaching at most 215 from the wheel centre plane; 48 V BLDC 500 W, 80 Nm continuous at the wheel, 160 Nm peak, top speed 0.83 m/s (39 rpm).
- Fork: one inboard side plate from the axle carrier up and over the tyre to the kingpin, clearance to the tyre >= 20.
- Steering: kingpin 40 dia in two taper roller bearings inside the housing (HOUSING z -30..130), steering gear motor on top, 60 Nm, self-locking or braked, absolute encoder, stops at +-47.
## Budget
- Chassis <= 180 kg without payload, payload 50 kg, design load case 230 kg. Centre of gravity <= 300 above ground at low driving height (first estimate 306..320: save weight high up).
- Targets: 30 deg climb, 20..25 deg side slope, body tilt <= 2 deg standing, <= 5 deg creeping, 150 step, 300 height difference between wheels, 4 of 4 wheels loaded, no roll-away and no collapse without power.
## CAD code rules
- Python 3.12, CadQuery 2.8. `from .common import Part, box, cylinder, drill, square_tube` (file attached). One module = one file with constants on top and `def parts() -> list[Part]`, solids drawn in the frame named in the job, FRONT LEFT corner, ids prefixed with the module name.
- Part.group is one of body, lower_arm, upper_arm, housing, steer, wheel, slider, shock. Real plate and tube thicknesses, real bolt holes, purchased parts as simple envelopes with catalogue mass (`process="bought"`).
- `if __name__ == "__main__":` prints id, mass, bounding box per part and raises on an invalid or multi-solid part. No dead code, no change notes. Leave no technical debt; keep the code clean.
