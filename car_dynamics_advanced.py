"""
Top-down car dynamics simulation with more advanced physics.

Additions over the base implementation:

1. Pacejka Magic Formula

2. Dynamic weight transfer / suspension

3. Tyre contamination

Original simulation by Oleg Klimov
"""

import math

import Box2D
import numpy as np

from gymnasium.error import DependencyNotInstalled

try:
    from Box2D.b2 import fixtureDef, polygonShape, revoluteJointDef
except ImportError as e:
    raise DependencyNotInstalled(
        'Box2D is not installed, you can install it by run `pip install swig` followed by `pip install "gymnasium[box2d]"`'
    ) from e


# variables
SIZE = 0.02
ENGINE_POWER = 100000000 * SIZE * SIZE
WHEEL_MOMENT_OF_INERTIA = 4000 * SIZE * SIZE
FRICTION_LIMIT = (
    1000000 * SIZE * SIZE
)  # friction ~= mass ~= size^2 (calculated implicitly using density)
WHEEL_R = 27
WHEEL_W = 14

WHEELPOS = [(-55, +80), (+55, +80), (-55, -82), (+55, -82)]
HULL_POLY1 = [(-60, +130), (+60, +130), (+60, +110), (-60, +110)]
HULL_POLY2 = [(-15, +120), (+15, +120), (+20, +20), (-20, 20)]
HULL_POLY3 = [
    (+25, +20), (+50, -10), (+50, -40), (+20, -90),
    (-20, -90), (-50, -40), (-50, -10), (-25, +20),
]
HULL_POLY4 = [(-50, -120), (+50, -120), (+50, -90), (-50, -90)]

WHEEL_COLOR = (0.000, 0.000, 0.000)
WHEEL_WHITE = (77, 77, 77)
# mud colours
MUD_COLOUR_F = (102 / 255, 102 / 255, 0.0) # small brown tint for brownifying the wheel
MUD_COLOR = (102, 102, 0)


# Pacejka Magic Formula variables

# longitudinal (drive / brake)
PACEJKA_B_LON = 11.0
PACEJKA_C_LON = 1.69
PACEJKA_D_LON = 1.0
PACEJKA_E_LON = 0.97

# lateral (cornering)
PACEJKA_B_LAT = 7.0
PACEJKA_C_LAT = 1.9
PACEJKA_D_LAT = 0.72
PACEJKA_E_LAT = 0.90

# minimum speed value used so the lateral slip angle does not go to infinity at low speeds
V_MIN = 0.5 # world-units / s

# speed below which tyre forces are blended to zero
# to stop instability at low speeds at low simulation rates
V_BLEND = 1.5   # world-units / s


# ----- weight transfer / suspension ----------------------------------------------
# static normal load per wheel (45 % front, 55 % rear)
STATIC_LOAD = [
    FRICTION_LIMIT * 0.90,   # [0] front-left
    FRICTION_LIMIT * 0.90,   # [1] front-right
    FRICTION_LIMIT * 1.10,   # [2] rear-left
    FRICTION_LIMIT * 1.10,   # [3] rear-right
]

# wheelbase and track width in world units used for weight transfer calculations
# calculated from wheelpos
WHEELBASE = (WHEELPOS[0][1] - WHEELPOS[2][1]) * SIZE
TRACK_WIDTH = (WHEELPOS[1][0] - WHEELPOS[0][0]) * SIZE

# virtual mass used exclusively for weight transfer calculations
VIRTUAL_MASS = 60.0 
CG_HEIGHT = 0.30 # center of gravity height in world units

LON_WT_COEFF = VIRTUAL_MASS * CG_HEIGHT / WHEELBASE
LAT_WT_COEFF = VIRTUAL_MASS * CG_HEIGHT / TRACK_WIDTH

# exponential moving-average coefficient for the acceleration smoother
ACCEL_ALPHA = 0.25 # weight of the current sample

# tyre contamination
CONTAMINATION_RATE = 2.0   # contamination increase per second while off track
CLEANING_RATE = 0.4     # contamination decrease per second while on track
MAX_GRIP_LOSS = 0.35    # max grip reduction at max contamination

# pacejka helper

def pacejka(
    slip: float,
    F_z: float,
    B: float, C: float, D: float, E: float,
    mu: float,
) -> float:
    D_eff = D * F_z * mu
    phi = B * slip - E * (B * slip - math.atan(B * slip))
    return D_eff * math.sin(C * math.atan(phi))


class Car:
    def __init__(self, world: Box2D.b2World, init_angle: float, init_x: float, init_y: float):
        self.world = world

        self.hull: Box2D.b2Body = self.world.CreateDynamicBody(
            position=(init_x, init_y),
            angle=init_angle,
            # cleaned this up a bit
            fixtures=[
                fixtureDef(
                    shape=polygonShape(
                        vertices=[(x * SIZE, y * SIZE) for x, y in poly]
                    ),
                    density=1.0,
                )
                for poly in (HULL_POLY1, HULL_POLY2, HULL_POLY3, HULL_POLY4) 
            ],
        )
        self.hull.color = (0.0, 0.0, 0.8) # blue car

        self.wheels = []
        self.fuel_spent = 0.0

        WHEEL_POLY = [
            (-WHEEL_W, +WHEEL_R),
            (+WHEEL_W, +WHEEL_R),
            (+WHEEL_W, -WHEEL_R),
            (-WHEEL_W, -WHEEL_R),
        ]

        for wx, wy in WHEELPOS:
            front_k = 1.0 if wy > 0 else 1.0 # fascinating but I'll leave it
            w = self.world.CreateDynamicBody(
                position=(init_x + wx * SIZE, init_y + wy * SIZE),
                angle=init_angle,
                fixtures=fixtureDef(
                    shape=polygonShape(
                        vertices=[
                            (x * front_k * SIZE, y * front_k * SIZE)
                            for x, y in WHEEL_POLY
                        ]
                    ),
                    density=0.1,
                    categoryBits=0x0020,
                    maskBits=0x001,
                    restitution=0.0,
                ),
            )
            w.wheel_rad = front_k * WHEEL_R * SIZE
            w.color = WHEEL_COLOR
            w.gas = 0.0
            w.brake = 0.0
            w.steer = 0.0
            w.phase = 0.0  # wheel angle
            w.omega = 0.0  # angular velocity
            w.contamination = 0.0 # 0 = clean, 1 = fully contaminated
            w.skid_start = None
            w.skid_particle = None

            rjd = revoluteJointDef(
                bodyA=self.hull,
                bodyB=w,
                localAnchorA=(wx * SIZE, wy * SIZE),
                localAnchorB=(0, 0),
                enableMotor=True,
                enableLimit=True,
                maxMotorTorque=180 * 900 * SIZE * SIZE,
                motorSpeed=0,
                lowerAngle=-0.4,
                upperAngle=+0.4,
            )
            w.joint = self.world.CreateJoint(rjd)
            w.tiles = set()
            w.userData = w
            self.wheels.append(w)

        self.drawlist  = self.wheels + [self.hull]
        self.particles: list = []

        # weight transfer state
        # low-pass-filtered hull acceleration (in world frame)
        self._prev_hull_vel = np.zeros(2)
        self._accel_smooth = np.zeros(2)


    def gas(self, gas):
        """control: rear wheel drive

        Args:
            gas (float): How much gas gets applied. Gets clipped between 0 and 1.
        """
        gas = np.clip(gas, 0, 1)
        for w in self.wheels[2:4]:
            diff = gas - w.gas
            if diff > 0.1:
                diff = 0.1  # gradually increase, but stop immediately
            w.gas += diff

    def brake(self, b):
        """control: brake

        Args:
            b (0..1): Degree to which the brakes are applied. More than 0.9 blocks the wheels to zero rotation
        """
        for w in self.wheels:
            w.brake = b

    def steer(self, s):
        """control: steer

        Args:
            s (-1..1): target position, it takes time to rotate steering wheel from side-to-side
        """
        self.wheels[0].steer = s
        self.wheels[1].steer = s

    def step(self, dt: float) -> None:
        """Advance the car physics by one time step of length dt (seconds)."""

        # steering
        for w in self.wheels:
            dir = np.sign(w.steer - w.joint.angle)
            val = abs(w.steer - w.joint.angle)
            w.joint.motorSpeed = dir * min(50.0 * val, 3.0)

        # weight transfer
        # approximate hull acceleration as dv/dt, smoothed by a low-pass filter
        hull_vel = np.array([self.hull.linearVelocity[0], self.hull.linearVelocity[1]])
        a_raw = (hull_vel - self._prev_hull_vel) / dt
        self._accel_smooth = (
            (1.0 - ACCEL_ALPHA) * self._accel_smooth + ACCEL_ALPHA * a_raw
        )
        self._prev_hull_vel = hull_vel.copy()

        # project acceleration onto the car's body axes
        hull_front_vector  = np.array(self.hull.GetWorldVector((0, 1))) # forward
        hull_side_vector = np.array(self.hull.GetWorldVector((1, 0))) # right
        a_long    = float(np.dot(self._accel_smooth, hull_front_vector))
        a_lat     = float(np.dot(self._accel_smooth, hull_side_vector))

        # calculate normal loads with weight transfer
        wheel_loads = self.calculate_wheel_loads(a_long, a_lat)

        # per-wheel tyre physics
        for i, w in enumerate(self.wheels):
            F_z = wheel_loads[i]
            on_track = len(w.tiles) > 0 # if the wheel is touching any track tiles, it's on-track

            # contamination calculation
            if on_track:
                w.contamination = max(0.0, w.contamination - CLEANING_RATE * dt)
            else:
                w.contamination = min(1.0, w.contamination + CONTAMINATION_RATE * dt)

            # simple wheel colour blend, can probably be done better
            c = w.contamination
            w.color = (
                WHEEL_COLOR[0] * (1.0 - c) + MUD_COLOUR_F[0] * c,
                WHEEL_COLOR[1] * (1.0 - c) + MUD_COLOUR_F[1] * c,
                WHEEL_COLOR[2] * (1.0 - c) + MUD_COLOUR_F[2] * c,
            )

            # surface grip
            surface_mu = 0.5  # off-track
            for tile in w.tiles:
                # temporary fix for less grip on tarmac
                surface_mu = max(surface_mu, tile.road_friction * 0.75) # on-track

            # contamination grip
            contamination_factor = 1.0 - MAX_GRIP_LOSS * w.contamination
            final_mu = surface_mu * contamination_factor

            # WHEEL_MOMENT_OF_INERTIA*np.square(w.omega)/2 = E -- energy
            # WHEEL_MOMENT_OF_INERTIA*w.omega * domega/dt = dE/dt = W -- power
            # domega = dt*W/WHEEL_MOMENT_OF_INERTIA/w.omega

            # add small coef not to divide by zero

            w.omega += (
                dt
                * ENGINE_POWER
                * w.gas
                / WHEEL_MOMENT_OF_INERTIA
                / (abs(w.omega) + 5.0)
            )
            self.fuel_spent += dt * ENGINE_POWER * w.gas

           
            if w.brake >= 0.9:
                w.omega = 0
            elif w.brake > 0:
                BRAKE_FORCE = 15  # radians per second
                dir = -np.sign(w.omega)
                val = BRAKE_FORCE * w.brake
                if abs(val) > abs(w.omega):
                    val = abs(w.omega)  # low speed => same as = 0
                w.omega += dir * val

            w.phase += w.omega * dt

            # pacejka slip calculations
            forward = w.GetWorldVector((0, 1))
            side = w.GetWorldVector((1, 0))
            v = w.linearVelocity    # wheel velocity vector
            vf = forward[0] * v[0] + forward[1] * v[1]  # forward component
            vs = side[0] * v[0] + side[1] * v[1]    # right component
            vr = w.omega * w.wheel_rad  # tyre peripheral (surface) velocity

            # fix for low speed instability
            # at very low speeds clamp to V_MIN so the slip ratios don't blow up
            v_ref = max(abs(vf), V_MIN)

            # longitudinal slip ratio kappa
            kappa = float(np.clip((vr - vf) / v_ref, -1.5, 3.0))

            # lateral slip angle alpha (radians)
            # alpha < 0 when the tyre is sliding rightward, > 0 when sliding leftward
            # to make the pacejka output naturally oppose the motion
            alpha = math.atan2(-vs, v_ref)

            # smoothly scale tyre forces to zero as the velocity of the tyre contact patch approaches zero
            # this prevents weird oscillations
            v_total = math.hypot(vf, vs)
            v_eff_lon = max(v_total, abs(vr))

            def smoothstep(x: float) -> float:
                t = min(max(x, 0.0), 1.0)
                return t * t * (3.0 - 2.0 * t)

            blend_lat = smoothstep(v_total / V_BLEND)
            blend_lon = smoothstep(v_eff_lon / V_BLEND)

            # --- pacejka forces -----------------------------------------------
            F_lon = pacejka(
                kappa, F_z,
                PACEJKA_B_LON, PACEJKA_C_LON, PACEJKA_D_LON, PACEJKA_E_LON,
                final_mu,
            ) * blend_lon
            F_lat = pacejka(
                alpha, F_z,
                PACEJKA_B_LAT, PACEJKA_C_LAT, PACEJKA_D_LAT, PACEJKA_E_LAT,
                final_mu,
            ) * blend_lat

            # both lat and lon forces are bounded by Fz * mu, but their sum can reach sqrt 2 * Fz * mu
            # when both are simultaneously at their maximum values.
            # we need to normalise both forces to stay within the friction limit
            F_peak = F_z * final_mu # peak force the tyre is allowed to exert on the road surface
            F_sq = F_lon ** 2 + F_lat ** 2
            if F_peak > 0 and F_sq > F_peak ** 2: # if we're above the friction limit, scale back to the limit
                scale = F_peak / math.sqrt(F_sq)
                F_lon *= scale
                F_lat *= scale
                F_sq = F_peak ** 2 # update for skid test below

            # skid particles
            grass = not on_track
            # trigger a skid trace when the tyre is working above 70 % of its available grip 
            if F_peak > 0 and F_sq > (0.7 * F_peak) ** 2:
                if (
                    w.skid_particle
                    and w.skid_particle.grass == grass
                    and len(w.skid_particle.poly) < 30
                ):
                    w.skid_particle.poly.append((w.position[0], w.position[1]))
                elif w.skid_start is None:
                    w.skid_start = w.position
                else:
                    w.skid_particle = self._create_particle(
                        w.skid_start, w.position, grass
                    )
                    w.skid_start = None
            else:
                w.skid_start = None
                w.skid_particle = None

            # use the longitudinal force to update the wheel's angular velocity
            w.omega -= dt * F_lon * w.wheel_rad / WHEEL_MOMENT_OF_INERTIA

            w.ApplyForceToCenter(
                (
                    F_lat  * side[0] + F_lon * forward[0],
                    F_lat  * side[1] + F_lon * forward[1],
                ),
                True,
            )

    # weight transfer helper function
    def calculate_wheel_loads(self, a_long: float, a_lat: float) -> list:
        d_long = LON_WT_COEFF * a_long
        d_lat  = LAT_WT_COEFF * a_lat

        loads = [
            STATIC_LOAD[0] - d_long * 0.5 - d_lat * 0.5,   # FL
            STATIC_LOAD[1] - d_long * 0.5 + d_lat * 0.5,   # FR
            STATIC_LOAD[2] + d_long * 0.5 - d_lat * 0.5,   # RL
            STATIC_LOAD[3] + d_long * 0.5 + d_lat * 0.5,   # RR
        ]
        return [max(0.0, fz) for fz in loads]

    def draw(self, surface, zoom, translation, angle, draw_particles=True):
        import pygame.draw

        if draw_particles:
            for p in self.particles:
                poly = [pygame.math.Vector2(c).rotate_rad(angle) for c in p.poly]
                poly = [
                    (
                        coords[0] * zoom + translation[0],
                        coords[1] * zoom + translation[1],
                    )
                    for coords in poly
                ]
                pygame.draw.lines(
                    surface, color=p.color, points=poly, width=2, closed=False
                )

        for obj in self.drawlist:
            for f in obj.fixtures:
                trans = f.body.transform
                path = [trans * v for v in f.shape.vertices]
                path = [(coords[0], coords[1]) for coords in path]
                path = [pygame.math.Vector2(c).rotate_rad(angle) for c in path]
                path = [
                    (
                        coords[0] * zoom + translation[0],
                        coords[1] * zoom + translation[1],
                    )
                    for coords in path
                ]
                color = [int(c * 255) for c in obj.color]

                pygame.draw.polygon(surface, color=color, points=path)

                if "phase" not in obj.__dict__:
                    continue
                a1 = obj.phase
                a2 = obj.phase + 1.2  # radians
                s1 = math.sin(a1)
                s2 = math.sin(a2)
                c1 = math.cos(a1)
                c2 = math.cos(a2)
                if s1 > 0 and s2 > 0:
                    continue
                if s1 > 0:
                    c1 = np.sign(c1)
                if s2 > 0:
                    c2 = np.sign(c2)
                white_poly = [
                    (-WHEEL_W * SIZE, +WHEEL_R * c1 * SIZE),
                    (+WHEEL_W * SIZE, +WHEEL_R * c1 * SIZE),
                    (+WHEEL_W * SIZE, +WHEEL_R * c2 * SIZE),
                    (-WHEEL_W * SIZE, +WHEEL_R * c2 * SIZE),
                ]
                white_poly = [trans * v for v in white_poly]

                white_poly = [(coords[0], coords[1]) for coords in white_poly]
                white_poly = [
                    pygame.math.Vector2(c).rotate_rad(angle) for c in white_poly
                ]
                white_poly = [
                    (
                        coords[0] * zoom + translation[0],
                        coords[1] * zoom + translation[1],
                    )
                    for coords in white_poly
                ]
                pygame.draw.polygon(surface, color=WHEEL_WHITE, points=white_poly)

    def _create_particle(self, point1, point2, grass):
        class Particle:
            pass

        p = Particle()
        p.color = WHEEL_COLOR if not grass else MUD_COLOR
        p.ttl = 1
        p.poly = [(point1[0], point1[1]), (point2[0], point2[1])]
        p.grass = grass
        self.particles.append(p)
        while len(self.particles) > 30:
            self.particles.pop(0)
        return p

    def destroy(self):
        self.world.DestroyBody(self.hull)
        self.hull = None
        for w in self.wheels:
            self.world.DestroyBody(w)
        self.wheels = []
