"""Preliminary elastic strength and stiffness checks for the terrain chassis."""

from dataclasses import dataclass
from math import pi, sqrt

import numpy as np


# Material: S355 structural steel.
E = 210_000.0                 # N/mm²
G = 81_000.0                  # N/mm²
YIELD = 355.0                # N/mm²
DENSITY = 7.85e-6            # kg/mm³

YIELD_SF_REQUIRED = 2.0
FATIGUE_SF_REQUIRED = 1.5
FATIGUE_LOAD_FRACTION = 1.0 / 3.0

# Screening fatigue strength, not a certified welded-detail endurance limit.
FATIGUE_STRENGTH = 160.0      # N/mm²

# Geometry: millimetres.
ARM_LENGTH = 350.0
ARM_WIDTH = 100.0
ARM_SEPARATION = 110.0
SHAFT_SPAN = 320.0
LEVER_RADIUS = 120.0
LEVER_PLATE_SPACING = 40.0
PIN_SPAN = 100.0
BEARING_SPAN = 110.0
FORK_HEIGHT = 265.0
FORK_OFFSET = 60.0
FORK_WIDTH = 80.0
TOWER_HEIGHT = 150.0
TOWER_SPAN = 100.0
TUNNEL_SPAN = 600.0
TUNNEL_WIDTH = 300.0

WHEEL_RADIUS = 205.0
WHEEL_OFFSET_X = 60.0
WHEEL_OFFSET_Z = 265.0

# Baseline sections.
LOWER_TUBE = (30.0, 2.0)
UPPER_TUBE = (30.0, 2.0)
SHAFT_TUBE = (40.0, 4.0)
LEVER_PLATES = (2, 8.0)
PIN_DIAMETER = 16.0
BEARING_BORE = 40.0
BEARING_OUTER_DIAMETER = 68.0
FORK_PLATE = 10.0
TOWER_PLATE = 6.0
TUNNEL_TUBE = (40.0, 3.0)

# Conservative load-sharing assumptions.
ARM_LOAD_SHARE = 0.5
TUBE_LOAD_SHARE = 0.5
LEVER_LOAD_SHARE = 0.5
TOWER_LOAD_SHARE = 0.5
TUNNEL_LOAD_SHARE = 0.25

# Boundary assumptions.
# Arm tubes: fixed at their inner ends, loaded at their outer ends.
# Shaft: simply supported between bearings, central transverse load.
# Pins: simply supported, central transverse load.
# Fork: cantilever with combined bending and torsion.
# Tower: cantilever with a load shared between two plates.
# Tunnel: simply supported longitudinal member.
# Deflections are elastic, small-displacement estimates.
#
# The specified interfaces do not define all bearing seats, welds,
# brackets, load paths or joint stiffnesses. Results are screening
# calculations, not validated structural certification.


@dataclass(frozen=True)
class LoadCase:
    name: str
    vertical: float
    lateral: float
    longitudinal: float


@dataclass(frozen=True)
class Section:
    name: str
    kind: str
    dimensions: tuple[float, ...]


@dataclass(frozen=True)
class Result:
    component: str
    case: str
    section: str
    stress: float
    deflection: float
    yield_factor: float
    fatigue_factor: float
    passed: bool
    smallest: str


LOAD_CASES = (
    LoadCase("Vertical", 3000.0, 0.0, 0.0),
    LoadCase("Lateral", 1500.0, 1000.0, 0.0),
    LoadCase("Longitudinal", 1500.0, 0.0, 1500.0),
)


def square_tube_properties(side: float, wall: float) -> tuple[float, float, float]:
    """Return area, second moment and elastic section modulus."""
    if side <= 0.0 or wall <= 0.0 or 2.0 * wall >= side:
        raise ValueError("Invalid square tube dimensions")

    inner = side - 2.0 * wall
    area = side**2 - inner**2
    inertia = (side**4 - inner**4) / 12.0
    return area, inertia, 2.0 * inertia / side


def round_tube_properties(
    diameter: float, wall: float
) -> tuple[float, float, float, float]:
    """Return area, bending inertia, bending modulus and polar inertia."""
    if diameter <= 0.0 or wall <= 0.0 or 2.0 * wall >= diameter:
        raise ValueError("Invalid round tube dimensions")

    inner = diameter - 2.0 * wall
    area = pi * (diameter**2 - inner**2) / 4.0
    inertia = pi * (diameter**4 - inner**4) / 64.0
    polar = 2.0 * inertia
    return area, inertia, 2.0 * inertia / diameter, polar


def round_bar_properties(diameter: float) -> tuple[float, float, float]:
    """Return area, bending inertia and elastic section modulus."""
    area = pi * diameter**2 / 4.0
    inertia = pi * diameter**4 / 64.0
    return area, inertia, 2.0 * inertia / diameter


def plate_properties(width: float, thickness: float) -> tuple[float, float, float]:
    """Return area, weak-axis inertia and section modulus."""
    if width <= 0.0 or thickness <= 0.0:
        raise ValueError("Invalid plate dimensions")

    area = width * thickness
    inertia = width * thickness**3 / 12.0
    return area, inertia, width * thickness**2 / 6.0


def equivalent_stress(normal: float, shear: float) -> float:
    """Calculate von Mises stress from normal and shear components."""
    return sqrt(normal**2 + 3.0 * shear**2)


def cantilever_deflection(force: float, length: float, inertia: float) -> float:
    """Return tip deflection of a cantilever under an end force."""
    return force * length**3 / (3.0 * E * inertia)


def simple_beam_deflection(force: float, length: float, inertia: float) -> float:
    """Return midspan deflection under a central point load."""
    return force * length**3 / (48.0 * E * inertia)


def safety_factors(stress: float) -> tuple[float, float]:
    """Return yield and screening fatigue safety factors."""
    if stress <= 0.0:
        return float("inf"), float("inf")

    yield_factor = YIELD / stress
    fatigue_factor = FATIGUE_STRENGTH / (
        stress * FATIGUE_LOAD_FRACTION
    )
    return yield_factor, fatigue_factor


def section_passes(stress: float) -> bool:
    """Check yield and fatigue screening requirements."""
    fy, ff = safety_factors(stress)
    return fy >= YIELD_SF_REQUIRED and ff >= FATIGUE_SF_REQUIRED


def arm_response(
    load: LoadCase,
    side: float,
    wall: float,
    share: float,
) -> tuple[float, float]:
    """Check two parallel cantilever tubes under combined wheel loads."""
    _, inertia, modulus = square_tube_properties(side, wall)

    transverse = np.array(
        [load.vertical, load.lateral, load.longitudinal],
        dtype=float,
    )

    force = float(np.linalg.norm(transverse)) * share * TUBE_LOAD_SHARE
    moment = force * ARM_LENGTH

    stress = moment / modulus
    deflection = cantilever_deflection(force, ARM_LENGTH, inertia)
    return stress, deflection


def shaft_response(
    load: LoadCase, diameter: float, wall: float
) -> tuple[float, float]:
    """Check torque shaft under combined bending and transmitted torque."""
    _, inertia, modulus, polar = round_tube_properties(diameter, wall)

    radial = float(np.hypot(load.vertical, load.longitudinal))
    bending_force = radial * ARM_LOAD_SHARE
    bending_moment = bending_force * SHAFT_SPAN / 4.0

    torque = radial * ARM_LENGTH * ARM_LOAD_SHARE

    normal = bending_moment / modulus
    shear = torque * (diameter / 2.0) / polar
    stress = equivalent_stress(normal, shear)

    bending_deflection = simple_beam_deflection(
        bending_force, SHAFT_SPAN, inertia
    )
    twist = torque * SHAFT_SPAN / (G * polar)
    torsional_deflection = ARM_LENGTH * twist

    return stress, float(np.hypot(bending_deflection, torsional_deflection))


def lever_response(
    load: LoadCase, count: int, thickness: float
) -> tuple[float, float]:
    """Check paired lever plates using weak-axis bending."""
    width = 40.0
    _, inertia, modulus = plate_properties(width, thickness)

    wheel_force = float(np.hypot(load.vertical, load.longitudinal))
    spring_force = wheel_force * ARM_LENGTH / LEVER_RADIUS
    force_per_plate = spring_force / count

    moment = force_per_plate * LEVER_RADIUS
    stress = moment / modulus
    deflection = cantilever_deflection(
        force_per_plate, LEVER_RADIUS, inertia
    )
    return stress, deflection


def pin_response(
    load: LoadCase, diameter: float
) -> tuple[float, float]:
    """Check a simply supported pin in bending and transverse shear."""
    area, inertia, modulus = round_bar_properties(diameter)
    force = float(
        np.linalg.norm(
            [load.vertical, load.lateral, load.longitudinal]
        )
    )

    bending = force * PIN_SPAN / 4.0
    normal = bending / modulus
    shear = 4.0 * force / (3.0 * area)

    stress = equivalent_stress(normal, shear)
    deflection = simple_beam_deflection(force, PIN_SPAN, inertia)
    return stress, deflection


def bearing_response(
    load: LoadCase, bore: float, outside: float
) -> tuple[float, float]:
    """Screen outer bearing envelope using projected bearing pressure."""
    if outside <= bore:
        raise ValueError("Bearing outside diameter must exceed bore")

    force = float(
        np.linalg.norm(
            [load.vertical, load.lateral, load.longitudinal]
        )
    )
    bearing_width = max(12.0, 0.35 * (outside - bore))
    projected_area = bore * bearing_width

    # Bearing contact pressure is not directly comparable with S355 yield.
    # This proxy screens steel support pressure only.
    stress = force / projected_area

    _, inertia, _ = round_bar_properties(bore)
    deflection = simple_beam_deflection(
        force, BEARING_SPAN, inertia
    )
    return stress, deflection


def fork_response(
    load: LoadCase, thickness: float
) -> tuple[float, float]:
    """Check fork side plate under bending and eccentric wheel loads."""
    _, inertia, modulus = plate_properties(FORK_WIDTH, thickness)

    transverse = float(np.hypot(load.lateral, load.longitudinal))
    bending_moment = (
        transverse * FORK_HEIGHT
        + load.vertical * FORK_OFFSET
    )

    normal = bending_moment / modulus
    shear_area = FORK_WIDTH * thickness
    shear = transverse / shear_area

    stress = equivalent_stress(normal, shear)

    deflection = cantilever_deflection(
        transverse, FORK_HEIGHT, inertia
    )
    return stress, deflection


def tower_response(
    load: LoadCase, thickness: float
) -> tuple[float, float]:
    """Check paired pivot tower plates as vertical cantilevers."""
    width = TOWER_SPAN
    _, inertia, modulus = plate_properties(width, thickness)

    lateral_force = float(
        np.hypot(load.lateral, load.longitudinal)
    ) * TOWER_LOAD_SHARE

    moment = lateral_force * TOWER_HEIGHT
    stress = moment / modulus
    deflection = cantilever_deflection(
        lateral_force, TOWER_HEIGHT, inertia
    )
    return stress, deflection


def tunnel_response(
    load: LoadCase, side: float, wall: float
) -> tuple[float, float]:
    """Check a longitudinal tunnel member as a simply supported beam."""
    _, inertia, modulus = square_tube_properties(side, wall)

    force = float(
        np.hypot(load.vertical, load.lateral)
    ) * TUNNEL_LOAD_SHARE

    moment = force * TUNNEL_SPAN / 4.0
    stress = moment / modulus
    deflection = simple_beam_deflection(
        force, TUNNEL_SPAN, inertia
    )
    return stress, deflection


def candidates(component: str) -> list[Section]:
    """Generate increasing standard or parametric screening sections."""
    sections: list[Section] = []

    if component in ("lower_arm", "upper_arm", "tunnel"):
        for side in (30, 35, 40, 45, 50, 60, 70, 80, 90, 100, 120):
            for wall in (2, 3, 4, 5, 6, 8, 10):
                if 2 * wall < side:
                    sections.append(
                        Section(
                            f"{side}x{side}x{wall}",
                            "square_tube",
                            (float(side), float(wall)),
                        )
                    )

    elif component == "shaft":
        for diameter in (40, 45, 50, 60, 70, 80, 90, 100, 120):
            for wall in (4, 5, 6, 8, 10, 12, 16, 20):
                if 2 * wall < diameter:
                    sections.append(
                        Section(
                            f"{diameter}x{wall}",
                            "round_tube",
                            (float(diameter), float(wall)),
                        )
                    )

    elif component == "lever":
        for thickness in (8, 10, 12, 15, 20, 25, 30, 40, 50):
            sections.append(
                Section(
                    f"2x{thickness} plate",
                    "lever",
                    (2.0, float(thickness)),
                )
            )

    elif component == "pin":
        for diameter in (16, 18, 20, 22, 25, 30, 35, 40, 45, 50):
            sections.append(
                Section(
                    f"dia {diameter}",
                    "round_bar",
                    (float(diameter),),
                )
            )

    elif component == "bearing":
        for bore in (40, 45, 50, 55, 60, 65, 70, 80):
            outside = bore + 28
            sections.append(
                Section(
                    f"{bore}/{outside}",
                    "bearing",
                    (float(bore), float(outside)),
                )
            )

    elif component in ("fork", "tower"):
        for thickness in (6, 8, 10, 12, 15, 20, 25, 30, 40, 50):
            sections.append(
                Section(
                    f"{thickness} plate",
                    "plate",
                    (float(thickness),),
                )
            )

    return sections


def section_area(section: Section) -> float:
    """Return material cross-sectional area for candidate ordering."""
    d = section.dimensions

    if section.kind == "square_tube":
        return square_tube_properties(*d)[0]
    if section.kind == "round_tube":
        return round_tube_properties(*d)[0]
    if section.kind == "round_bar":
        return round_bar_properties(*d)[0]
    if section.kind == "lever":
        return d[0] * 40.0 * d[1]
    if section.kind == "plate":
        return 100.0 * d[0]
    if section.kind == "bearing":
        return pi * (d[1] ** 2 - d[0] ** 2) / 4.0

    raise ValueError(f"Unknown section kind: {section.kind}")


def evaluate(
    component: str,
    load: LoadCase,
    dimensions: tuple[float, ...],
) -> tuple[float, float]:
    """Dispatch component strength and stiffness calculations."""
    if component == "lower_arm":
        return arm_response(load, *dimensions, ARM_LOAD_SHARE)

    if component == "upper_arm":
        return arm_response(load, *dimensions, ARM_LOAD_SHARE)

    if component == "shaft":
        return shaft_response(load, *dimensions)

    if component == "lever":
        return lever_response(
            load, int(dimensions[0]), dimensions[1]
        )

    if component == "pin":
        return pin_response(load, *dimensions)

    if component == "bearing":
        return bearing_response(load, *dimensions)

    if component == "fork":
        return fork_response(load, *dimensions)

    if component == "tower":
        return tower_response(load, *dimensions)

    if component == "tunnel":
        return tunnel_response(load, *dimensions)

    raise ValueError(f"Unknown component: {component}")


def baseline_sections() -> dict[str, Section]:
    """Return frozen-interface baseline section definitions."""
    return {
        "lower_arm": Section(
            "30x30x2", "square_tube", LOWER_TUBE
        ),
        "upper_arm": Section(
            "30x30x2", "square_tube", UPPER_TUBE
        ),
        "shaft": Section(
            "40x4", "round_tube", SHAFT_TUBE
        ),
        "lever": Section(
            "2x8 plate", "lever", LEVER_PLATES
        ),
        "pin": Section(
            "dia 16", "round_bar", (PIN_DIAMETER,)
        ),
        "bearing": Section(
            "40/68", "bearing",
            (BEARING_BORE, BEARING_OUTER_DIAMETER),
        ),
        "fork": Section(
            "10 plate", "plate", (FORK_PLATE,)
        ),
        "tower": Section(
            "6 plate", "plate", (TOWER_PLATE,)
        ),
        "tunnel": Section(
            "40x40x3", "square_tube", TUNNEL_TUBE
        ),
    }


def smallest_passing_section(component: str) -> str:
    """Find the lightest candidate passing all three load cases."""
    valid: list[Section] = []

    for section in candidates(component):
        if all(
            section_passes(
                evaluate(component, case, section.dimensions)[0]
            )
            for case in LOAD_CASES
        ):
            valid.append(section)

    if not valid:
        return "NONE"

    return min(valid, key=section_area).name


def calculate() -> list[Result]:
    """Evaluate all baseline components and their candidate replacements."""
    results: list[Result] = []
    baselines = baseline_sections()

    for component, section in baselines.items():
        smallest = smallest_passing_section(component)

        for case in LOAD_CASES:
            stress, deflection = evaluate(
                component, case, section.dimensions
            )
            fy, ff = safety_factors(stress)

            results.append(
                Result(
                    component=component,
                    case=case.name,
                    section=section.name,
                    stress=stress,
                    deflection=deflection,
                    yield_factor=fy,
                    fatigue_factor=ff,
                    passed=section_passes(stress),
                    smallest=smallest,
                )
            )

    return results


def print_results(results: list[Result]) -> None:
    """Print structural screening results and interface conflicts."""
    print("TERRAIN CHASSIS STRUCTURAL SCREENING")
    print("=" * 120)
    print(f"Material: S355 | E={E:.0f} MPa | G={G:.0f} MPa")
    print(
        f"Yield SF >= {YIELD_SF_REQUIRED:.2f} | "
        f"Fatigue SF >= {FATIGUE_SF_REQUIRED:.2f} "
        f"at {FATIGUE_LOAD_FRACTION:.3f} load"
    )
    print(
        f"Fatigue screening strength: {FATIGUE_STRENGTH:.0f} MPa"
    )
    print()

    header = (
        f"{'Component':<12} {'Case':<14} {'Baseline':<14} "
        f"{'Stress MPa':>11} {'Defl mm':>10} "
        f"{'SF yield':>10} {'SF fat':>9} "
        f"{'Status':>8} {'Smallest passing':<20}"
    )
    print(header)
    print("-" * len(header))

    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(
            f"{result.component:<12} "
            f"{result.case:<14} "
            f"{result.section:<14} "
            f"{result.stress:>11.1f} "
            f"{result.deflection:>10.2f} "
            f"{result.yield_factor:>10.2f} "
            f"{result.fatigue_factor:>9.2f} "
            f"{status:>8} "
            f"{result.smallest:<20}"
        )

    failures = [result for result in results if not result.passed]

    print()
    print(f"Checks: {len(results)}")
    print(f"Passed: {len(results) - len(failures)}")
    print(f"Failed: {len(failures)}")

    if failures:
        print()
        print("BASELINE INTERFACE CONFLICTS")
        for component in baseline_sections():
            component_failures = [
                result for result in failures
                if result.component == component
            ]
            if component_failures:
                print(
                    f"  {component}: specified section fails; "
                    f"smallest screening replacement = "
                    f"{component_failures[0].smallest}"
                )

    print()
    print("ENGINEERING LIMITATIONS")
    print(
        "  Fatigue uses a nominal stress screen, not welded-detail "
        "S-N curves or load-cycle spectra."
    )
    print(
        "  Bearing pressure is a support proxy; bearing dynamic/static "
        "ratings and life require catalogue verification."
    )
    print(
        "  Deflections are local elastic estimates, not a coupled "
        "wheel-to-body compliance solution."
    )
    print(
        "  Welds, bolt groups, keyways, local buckling, plate instability, "
        "joint contact and stress concentrations are not checked."
    )
    print(
        "  Shaft torque and member force distributions are conservative "
        "idealizations requiring free-body validation."
    )
    print(
        "  Candidate sections are screening alternatives, not authorized "
        "changes to frozen CAD interfaces."
    )


def main() -> None:
    """Run the structural screening report."""
    results = calculate()
    print_results(results)


if __name__ == "__main__":
    main()
