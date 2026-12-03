# my_team.py
# ---------------
# Licensing Information: Please do not distribute or publish solutions to this
# project. You are free to use and extend these projects for educational
# purposes. The Pacman AI projects were developed at UC Berkeley, primarily by
# John DeNero (denero@cs.berkeley.edu) and Dan Klein (klein@cs.berkeley.edu).
# For more info, see http://inst.eecs.berkeley.edu/~cs188/sp09/pacman.html
#
# Team strategy (course techniques used):
#   * BFS (L3) for exact distance maps and dead-end analysis.
#   * A* (L4) with an admissible heuristic (unit-cost BFS distance) on a
#     weighted grid: dead-end corridors and cells near ghosts cost more.
#   * Depth-limited Minimax with alpha-beta pruning (L5), or Expectimax,
#     with iterative deepening, used whenever an enemy is within 5 cells.
#   * Linear evaluation functions (features x weights, L9) at the search leaves.
#
#   Agent 1 (attacker): only collects food, returns home when the carried food
#   "weight" is too high (far dots weigh more), avoids enemies with minimax.
#   Agent 2 (defender): patrols the food closest to the border, investigates
#   food that disappears, chases invaders with minimax.
#   Role switching: big lead -> two defenders (one per half of the map);
#   big deficit -> two attackers; long quiet period -> defender does one raid.

import heapq
import random
import time
import traceback
import os

from contest.capture_agents import CaptureAgent
from contest.game import Directions

#########################
# Tunable parameters    #
#########################

SEARCH_MODE = 'minimax'     # 'minimax' (alpha-beta) or 'expectimax'
DANGER_RADIUS = 5           # enemies within this maze distance trigger the search
TIME_BUDGET = 0.6           # seconds per move used by the search (limit is 1s)
MAX_DEPTH = 8               # max number of own moves searched (iterative deepening)
MAX_THREATS = 2             # max enemies simulated in the search tree

CARRY_LIMIT = 7.0           # weighted food carried before going home
RAID_CARRY_LIMIT = 3.0      # same, for the defender's short raids
DIST_SCALE = 6.0            # dot weight = 1 + distance_to_home / DIST_SCALE
GHOST_HOME_WEIGHT = 3.0     # ghost close + carried weight >= this -> go home

DEAD_END_WEIGHT = 1.0       # extra A* cost per dead-end depth (no ghost seen)
DEAD_END_WEIGHT_DANGER = 6.0  # extra A* cost per dead-end depth (ghost seen)

EAT_SCARED_TIMER = 10       # scared ghost only hunted if its timer < this ...
EAT_SCARED_DIST = 2         # ... and it is this close (or 1 cell away always)
HUNT_RADIUS = 3             # attacker on our side eats invaders this close
CAPSULE_RADIUS = 8          # when chased, run for a capsule this close (if safe)

LEAD_ENTER, LEAD_EXIT = 10, 6        # score lead to switch to 2 defenders / back
DEFICIT_ENTER, DEFICIT_EXIT = 8, 4   # score deficit to switch to 2 attackers / back

FINAL_PUSH_FOOD = 5         # defender joins the attack when fewer dots remain
RAID_PATIENCE = 60         # own moves without invader evidence before a raid
PATROL_K = 4                # number of border-closest food dots in the patrol
FOCUS_MOVES = 20            # moves spent patrolling around a vanished dot

SCARED_MARGIN = 4           # ignore carry limit while enemies stay scared longer
                            # than (my distance home + this margin)
STALL_TURNS = 8             # turns without progress near the border before
                            # switching crossing point (stand-off breaker)
STALL_ZONE = 4              # "near the border" = at most this far from it
FORCED_TURNS = 25           # max turns spent relocating to the new crossing
NOISE_WEIGHT = 30.0         # A* cost per unit of "probable unseen ghost" nearby
NOISE_TOP_CELLS = 15        # most likely cells per unseen enemy used for the cost
NOISE_HALF = 6              # sonar noise is uniform in [-6, +6]
CUTOFF_CARRY = 4            # invader carrying this many dots -> wait at its exit
CHASE_STALL_TURNS = 8       # chasing this many turns without closing in -> exit
LOOP_WEIGHT = 3.0           # A* cost for re-visiting a recent cell (attacker)
LOOP_MEMORY = 12            # how many recent positions are remembered
LOOP_BORDER_ZONE = 2        # no loop penalty this close to the border
EXIT_WAIT_TURNS = 12        # max turns waiting at the exit while the invader
                            # is not heading home (then chase for a while)
DEFENSE_CROSS_COST = 100000 # minimax penalty for crossing while defending
RAID_ENABLED = True         # defender's occasional raid after a quiet period

# Information shared by the two agents of a team, keyed by "is red".
TEAM_INFO = {}

DEBUG = os.environ.get('PACDEBUG') == '1'


#################
# Team creation #
#################

def create_team(first_index, second_index, is_red,
                first='AttackerAgent', second='DefenderAgent', num_training=0):
    return [eval(first)(first_index), eval(second)(second_index)]


class SearchTimeout(Exception):
    pass


##########
# Agents #
##########

class ContestAgent(CaptureAgent):
    """Common machinery: precomputed maps, A*, minimax/expectimax, roles."""

    BASE_ROLE = 'attacker'

    def __init__(self, index, time_for_computing=.1):
        super().__init__(index, time_for_computing)
        self.start = None
        self.turn = 0
        self.turn_start = 0.0
        self.prev_food = None          # enemy food at my previous turn
        self.prev_defending = None     # our food at my previous turn
        self.carried = []              # weights of dots carried right now
        self.patrol_idx = 0
        self.handled_vanish = None
        self.focus_center = None
        self.focus_until = -1
        self.raiding = False
        self.raid_crossed = False
        self.raid_start_time = 0
        self.beliefs = {}              # enemy index -> {cell: probability}
        self.recent = []               # my last positions (anti-loop)
        self.was_pacman = False
        self.exit_cell = None          # border cell where I came back home
        self.forced_entry = None       # entry chosen after a border stall
        self.forced_until = 0
        self.prog_key = None           # progress tracking (stand-off breaker)
        self.prog_best = None
        self.stall = 0
        self.chase_target = None       # defender: invader being chased
        self.chase_best = None
        self.chase_stall = 0
        self.exit_wait = 0             # turns spent waiting at an invader's exit
        self.invader_home_d = {}       # invader -> its last distance to the border

    # ------------------------------------------------------------------ #
    # Initialisation (15 s allowance): precompute everything static.     #
    # ------------------------------------------------------------------ #
    def register_initial_state(self, game_state):
        CaptureAgent.register_initial_state(self, game_state)  # maze distances
        self.start = game_state.get_agent_position(self.index)

        walls = game_state.get_walls()
        self.width, self.height = walls.width, walls.height
        mid = self.width // 2
        self.cells = [(x, y) for x in range(self.width) for y in range(self.height)
                      if not walls[x][y]]
        cell_set = set(self.cells)

        # Adjacency list: cell -> [(action, neighbour)]
        moves = ((Directions.NORTH, (0, 1)), (Directions.SOUTH, (0, -1)),
                 (Directions.EAST, (1, 0)), (Directions.WEST, (-1, 0)))
        self.neighbors = {}
        for (x, y) in self.cells:
            self.neighbors[(x, y)] = [(a, (x + dx, y + dy)) for a, (dx, dy) in moves
                                      if (x + dx, y + dy) in cell_set]

        # Our half of the map and the border column on our side.
        if self.red:
            self.home = {c for c in self.cells if c[0] < mid}
            border_x, other_x = mid - 1, mid
        else:
            self.home = {c for c in self.cells if c[0] >= mid}
            border_x, other_x = mid, mid - 1
        self.border = [c for c in self.cells
                       if c[0] == border_x and (other_x, c[1]) in cell_set]
        if not self.border:
            self.border = [c for c in self.cells if c[0] == border_x]
        # For each border cell, the enemy-side cell right across it.
        self.across = {b: (other_x, b[1]) for b in self.border if (other_x, b[1]) in cell_set}

        # Belief about every enemy's position: at the start it is at its spawn.
        for e in self.get_opponents(game_state):
            spawn = tuple(int(v) for v in game_state.get_agent_state(e).start.get_position())
            self.beliefs[e] = {spawn: 1.0}

        self.dist_home = self.bfs(self.border)     # steps to reach our side
        self.dead_end = self.compute_dead_ends()   # 0 = safe, k = k steps deep

        # Half of the map assigned when both agents share a role.
        self.half = 'top' if self.BASE_ROLE == 'attacker' else 'bottom'

        if self.index == min(self.get_team(game_state)) or self.red not in TEAM_INFO:
            TEAM_INFO[self.red] = {'mode': 'normal', 'vanished': None,
                                   'last_invader_time': game_state.data.timeleft}

    def bfs(self, sources, allowed=None):
        """Multi-source BFS (L3): distance from every reachable cell to the sources."""
        dist = {}
        frontier = []
        for s in sources:
            if s not in dist and (allowed is None or s in allowed):
                dist[s] = 0
                frontier.append(s)
        i = 0
        while i < len(frontier):
            c = frontier[i]
            i += 1
            for _, n in self.neighbors[c]:
                if n not in dist and (allowed is None or n in allowed):
                    dist[n] = dist[c] + 1
                    frontier.append(n)
        return dist

    def compute_dead_ends(self):
        """
        Peel off cells with at most one free neighbour until none are left:
        the peeled cells are dead-end corridors. Their depth is the BFS
        distance to the remaining 'core' (cells that are part of a loop).
        """
        degree = {c: len(self.neighbors[c]) for c in self.cells}
        removed = set()
        stack = [c for c in self.cells if degree[c] <= 1]
        while stack:
            c = stack.pop()
            if c in removed:
                continue
            removed.add(c)
            for _, n in self.neighbors[c]:
                if n not in removed:
                    degree[n] -= 1
                    if degree[n] <= 1:
                        stack.append(n)
        core = [c for c in self.cells if c not in removed]
        if not core:
            return {c: 0 for c in self.cells}
        depth = self.bfs(core)
        return {c: depth.get(c, 0) for c in self.cells}

    # ------------------------------------------------------------------ #
    # Small helpers                                                      #
    # ------------------------------------------------------------------ #
    def my_pos(self, game_state):
        return game_state.get_agent_position(self.index)

    def dist(self, a, b):
        return self.get_maze_distance(a, b)

    def in_half(self, pos, half):
        if half is None:
            return True
        return pos[1] >= self.height / 2.0 if half == 'top' else pos[1] < self.height / 2.0

    def visible_enemies(self, game_state):
        result = []
        for i in self.get_opponents(game_state):
            pos = game_state.get_agent_position(i)
            if pos is not None:
                result.append((i, game_state.get_agent_state(i), pos))
        return result

    def moves_left(self, game_state):
        return game_state.data.timeleft // 4

    def info(self):
        return TEAM_INFO[self.red]

    def step_towards(self, game_state, target):
        pos = self.my_pos(game_state)
        legal = game_state.get_legal_actions(self.index)
        best, best_d = None, None
        for action, n in self.neighbors[pos]:
            if action in legal:
                d = self.dist(n, target)
                if best_d is None or d < best_d:
                    best, best_d = action, d
        return best

    # ------------------------------------------------------------------ #
    # A* (L4)                                                            #
    # ------------------------------------------------------------------ #
    def astar_action(self, game_state, goals, cost_fn=None, allowed=None):
        """
        A* from my position to the cheapest goal. Step costs come from cost_fn
        (>= 1). The heuristic is the unit-cost BFS distance to the nearest goal,
        which is admissible because every step costs at least 1.
        Returns the first action of the path, or None if no path exists.
        """
        start = self.my_pos(game_state)
        goals = {g for g in goals if allowed is None or g in allowed}
        if not goals:
            return None
        if start in goals:
            return Directions.STOP
        h = self.bfs(goals, allowed)
        if start not in h:
            return None
        counter = 0
        frontier = [(h[start], 0, counter, start, None)]
        best_g = {start: 0}
        while frontier:
            _, g, _, cell, first = heapq.heappop(frontier)
            if cell in goals:
                return first
            if g > best_g.get(cell, float('inf')):
                continue
            for action, n in self.neighbors[cell]:
                if n not in h:
                    continue
                ng = g + (cost_fn(n) if cost_fn else 1)
                if ng < best_g.get(n, float('inf')):
                    best_g[n] = ng
                    counter += 1
                    heapq.heappush(frontier, (ng + h[n], ng, counter, n,
                                              first if first is not None else action))
        return None

    # ------------------------------------------------------------------ #
    # Minimax with alpha-beta / Expectimax (L5), iterative deepening      #
    # ------------------------------------------------------------------ #
    def search(self, game_state, threats, evaluate):
        """
        Simulates me + the given enemies (teammate and unseen enemies are
        ignored). Depth is counted in my own moves; it grows until the time
        budget runs out and the deepest completed result is used.
        """
        order = [self.index] + threats
        deadline = self.turn_start + TIME_BUDGET
        best_action = None
        for depth in range(1, MAX_DEPTH + 1):
            try:
                best_action = self.search_root(game_state, order, depth, evaluate, deadline)
            except SearchTimeout:
                break
        return best_action

    def respawns(self, before, after, order, flags):
        """
        Agents whose position jumped more than one cell were eaten and sent
        back to their start. Returns the updated set of eaten agents.
        """
        for idx in order:
            p0 = before.get_agent_position(idx)
            p1 = after.get_agent_position(idx)
            if p0 is not None and p1 is not None and                     abs(p0[0] - p1[0]) + abs(p0[1] - p1[1]) > 1:
                flags = flags | {idx}
        return flags

    def search_root(self, state, order, depth, evaluate, deadline):
        actions = state.get_legal_actions(self.index)
        # Try non-STOP actions first so ties prefer moving.
        actions.sort(key=lambda a: a == Directions.STOP)
        best_action, best_value = None, float('-inf')
        alpha, beta = float('-inf'), float('inf')
        for action in actions:
            succ = state.generate_successor(self.index, action)
            flags = self.respawns(state, succ, order, frozenset())
            value = self.search_value(succ, order, 1, depth, alpha, beta, evaluate, deadline, flags)
            if DEBUG: print('      d%d %s=%s' % (depth, action, value))
            if value > best_value:
                best_action, best_value = action, value
            alpha = max(alpha, best_value)
        return best_action

    def search_value(self, state, order, turn, depth, alpha, beta, evaluate, deadline, flags):
        if time.time() > deadline:
            raise SearchTimeout()
        if turn == len(order):          # every agent moved: one level deeper
            turn = 0
            depth -= 1
        if depth == 0 or state.is_over() or self.index in flags:
            return evaluate(state, flags)
        agent = order[turn]
        if agent in flags or state.get_agent_state(agent).get_position() is None:
            # eaten / unseen agents are not simulated any further
            return self.search_value(state, order, turn + 1, depth, alpha, beta,
                                     evaluate, deadline, flags)
        actions = state.get_legal_actions(agent)

        def child(a):
            succ = state.generate_successor(agent, a)
            return self.search_value(succ, order, turn + 1, depth, alpha, beta, evaluate,
                                     deadline, self.respawns(state, succ, order, flags))

        if agent == self.index:         # MAX node (me)
            value = float('-inf')
            for a in actions:
                value = max(value, child(a))
                if value >= beta:
                    return value
                alpha = max(alpha, value)
            return value

        if SEARCH_MODE == 'expectimax':  # CHANCE node: enemy moves uniformly at random
            return sum(child(a) for a in actions) / len(actions)

        value = float('inf')            # MIN node: enemy plays against me
        for a in actions:
            value = min(value, child(a))
            if value <= alpha:
                return value
            beta = min(beta, value)
        return value

    # ------------------------------------------------------------------ #
    # Main decision loop                                                 #
    # ------------------------------------------------------------------ #
    def choose_action(self, game_state):
        self.turn_start = time.time()
        self.turn += 1
        action = None
        try:
            action = self.decide(game_state)
        except Exception:
            traceback.print_exc()
        legal = game_state.get_legal_actions(self.index)
        if action not in legal:
            moving = [a for a in legal if a != Directions.STOP]
            action = random.choice(moving or legal)
        return action

    def decide(self, game_state):
        self.update_mode(game_state)
        self.observe(game_state)
        role = self.current_role(game_state)
        if DEBUG:
            me = game_state.get_agent_state(self.index)
            print('T%d a%d %s mode=%s pos=%s pac=%s carry=%d scared=%d' % (self.turn, self.index, role, self.info()['mode'], self.my_pos(game_state), me.is_pacman, me.num_carrying, me.scared_timer))
        if role == 'attacker':
            return self.attack(game_state, CARRY_LIMIT)
        if role == 'raider':
            return self.attack(game_state, RAID_CARRY_LIMIT)
        if role == 'returner':
            return self.attack(game_state, CARRY_LIMIT, force_return=True)
        return self.defend(game_state)

    def update_mode(self, game_state):
        """Team mode with hysteresis so it does not flicker around a threshold."""
        info = self.info()
        score = self.get_score(game_state)   # > 0 means we are winning
        mode = info['mode']
        if mode == 'normal':
            if score >= LEAD_ENTER:
                mode = 'defend_both'
            elif score <= -DEFICIT_ENTER:
                mode = 'attack_both'
        elif mode == 'defend_both' and score < LEAD_EXIT:
            mode = 'normal'
        elif mode == 'attack_both' and score > -DEFICIT_EXIT:
            mode = 'normal'
        info['mode'] = mode

    def observe(self, game_state):
        """Track vanished defended food, visible invaders and carried food weight."""
        info = self.info()
        now = game_state.data.timeleft
        pos = self.my_pos(game_state)
        me = game_state.get_agent_state(self.index)

        defending = set(self.get_food_you_are_defending(game_state).as_list())
        if self.prev_defending is not None:
            vanished = self.prev_defending - defending
            if vanished:
                # If several vanished, take the one closest to the border (deepest is less likely)
                spot = min(vanished, key=lambda f: self.dist_home.get(f, 0))
                info['vanished'] = (spot, now)
                info['last_invader_time'] = now
        self.prev_defending = defending

        if any(st.is_pacman for _, st, _ in self.visible_enemies(game_state)):
            info['last_invader_time'] = now

        if not me.is_pacman:
            self.carried = []            # deposited or eaten
        elif self.prev_food is not None and pos in self.prev_food:
            self.carried.append(1.0 + self.dist_home.get(pos, 0) / DIST_SCALE)
        self.prev_food = set(self.get_food(game_state).as_list())

        # Crossing bookkeeping: where I came back home (to re-enter there) and
        # recent positions (anti-loop). Coming home or dying clears the
        # history, so going back the way I came is never penalised.
        if self.was_pacman and not me.is_pacman:
            self.exit_cell = pos if pos != self.start else None
            self.recent = []
        if me.is_pacman:
            self.exit_cell = None
            if not self.was_pacman:
                self.forced_entry = None         # crossed: relocation done
        elif pos == self.start:
            self.recent = []
            self.forced_entry = None             # died
        self.was_pacman = me.is_pacman
        self.recent.append(pos)
        self.recent = self.recent[-LOOP_MEMORY:]

        self.update_beliefs(game_state)

    # ------------------------------------------------------------------ #
    # Where are the enemies we cannot see? (noisy distances)             #
    # ------------------------------------------------------------------ #
    def update_beliefs(self, game_state):
        """
        Probability of each cell holding each unseen enemy. Every turn:
          1. elapse time: the enemy may have moved to any neighbour (or stayed);
          2. observe: keep only cells consistent with the noisy distance
             (true distance +-6), with its side of the map (is_pacman tells
             us that) and with not being seen by me or my teammate.
        """
        my_pos = self.my_pos(game_state)
        team_pos = [game_state.get_agent_position(i) for i in self.get_team(game_state)]
        team_pos = [p for p in team_pos if p is not None]
        readings = game_state.get_agent_distances()

        for e in self.get_opponents(game_state):
            seen = game_state.get_agent_position(e)
            if seen is not None:
                self.beliefs[e] = {seen: 1.0}
                continue
            st = game_state.get_agent_state(e)
            reading = readings[e] if readings else None

            def consistent(c):
                if (c in self.home) != st.is_pacman:
                    return False
                for t in team_pos:
                    if abs(c[0] - t[0]) + abs(c[1] - t[1]) <= 5:
                        return False                     # we would see it
                if reading is not None and \
                        abs(abs(c[0] - my_pos[0]) + abs(c[1] - my_pos[1]) - reading) > NOISE_HALF:
                    return False
                return True

            new = {}
            for c, p in self.beliefs.get(e, {}).items():
                options = [c] + [n for _, n in self.neighbors[c]]
                share = p / len(options)
                for n in options:
                    new[n] = new.get(n, 0.0) + share
            new = {c: p for c, p in new.items() if consistent(c)}
            total = sum(new.values())
            if total <= 0:                               # lost track: restart uniformly
                candidates = [c for c in self.cells if consistent(c)]
                if not candidates:
                    candidates = [tuple(int(v) for v in st.start.get_position())]
                new = {c: 1.0 for c in candidates}
                total = float(len(candidates))
            self.beliefs[e] = {c: p / total for c, p in new.items()}

    def noise_danger(self, game_state):
        """
        Danger map from unseen enemy ghosts: each of their most likely cells
        spreads its probability to the cells within 2 steps (closer = more).
        """
        danger = {}
        for e in self.get_opponents(game_state):
            if game_state.get_agent_position(e) is not None:
                continue                                 # visible: handled elsewhere
            st = game_state.get_agent_state(e)
            if st.is_pacman or st.scared_timer > 3:
                continue                                 # not a threat to a pacman
            top = sorted(self.beliefs.get(e, {}).items(), key=lambda kv: -kv[1])[:NOISE_TOP_CELLS]
            for c, p in top:
                frontier, seen = [c], {c}
                for d in range(3):
                    for cell in frontier:
                        danger[cell] = danger.get(cell, 0.0) + p * (3 - d)
                    nxt = []
                    for cell in frontier:
                        for _, n in self.neighbors[cell]:
                            if n not in seen:
                                seen.add(n)
                                nxt.append(n)
                    frontier = nxt
        return danger

    def likely_position(self, e):
        belief = self.beliefs.get(e)
        if not belief:
            return None
        return max(belief.items(), key=lambda kv: kv[1])[0]

    def current_role(self, game_state):
        info = self.info()
        me = game_state.get_agent_state(self.index)
        mode = info['mode']

        if mode == 'attack_both':
            self.raiding = False
            return 'attacker'
        if mode == 'defend_both':
            self.raiding = False
            if me.is_pacman and me.num_carrying > 0:
                return 'returner'
            return 'defender'

        if self.BASE_ROLE == 'attacker':
            if len(self.get_food(game_state).as_list()) <= 2 and me.num_carrying == 0:
                return 'defender'        # nothing left to win: help defending
            return 'attacker'

        # Base defender, final push: few dots left to collect -> stop defending
        # and attack too (while there is still something to collect or to bring
        # home; with <= 2 dots left the game cannot be won by eating more).
        food_left = len(self.get_food(game_state).as_list())
        if food_left < FINAL_PUSH_FOOD and (food_left > 2 or me.num_carrying > 0):
            self.raiding = False
            return 'attacker'

        # Base defender in normal mode: occasional raid when nothing happens.
        now = game_state.data.timeleft
        if self.raiding:
            invader_since_raid = info['last_invader_time'] < self.raid_start_time
            if me.is_pacman:
                self.raid_crossed = True
            if self.raid_crossed and not me.is_pacman:
                self.raiding = False                     # back home: raid over
                info['last_invader_time'] = now
                return 'defender'
            if invader_since_raid:
                if me.is_pacman:
                    return 'returner'                    # abort: go defend
                self.raiding = False
                return 'defender'
            return 'raider'

        quiet = info['last_invader_time'] - now          # global moves since evidence
        if RAID_ENABLED and quiet > RAID_PATIENCE * 4:
            self.raiding = True
            self.raid_crossed = False
            self.raid_start_time = now
            return 'raider'
        return 'defender'

    # ------------------------------------------------------------------ #
    # Attacker                                                           #
    # ------------------------------------------------------------------ #
    def should_return(self, game_state, carry_limit, food_left):
        me = game_state.get_agent_state(self.index)
        if me.num_carrying == 0:
            return False
        pos = self.my_pos(game_state)
        if food_left <= 2:
            return True                                   # cannot eat more
        if food_left <= 3 and len(self.get_food_you_are_defending(game_state).as_list()) > food_left:
            return True                                   # endgame: one by one
        if sum(self.carried) >= carry_limit and not self.scared_window(game_state, pos):
            return True                                   # (ignored while enemies are scared)
        if self.dist_home.get(pos, 0) + 3 >= self.moves_left(game_state):
            return True                                   # time is running out
        if self.info()['mode'] == 'defend_both':
            return True
        return False

    def scared_window(self, game_state, pos):
        """
        True while every enemy stays scared long enough for me to get home
        (scared timer > distance home + margin): nobody can eat me, so the
        carry limit does not apply and I keep eating.
        """
        timers = [game_state.get_agent_state(e).scared_timer
                  for e in self.get_opponents(game_state)]
        return bool(timers) and min(timers) > self.dist_home.get(pos, 0) + SCARED_MARGIN

    def choose_entry(self, game_state, pos):
        """
        Border cell whose enemy-side neighbour is farthest from the enemy
        ghosts (seen, or most likely position from the noisy readings).
        Ties are broken by being closer to me.
        """
        ghosts = []
        for e in self.get_opponents(game_state):
            st = game_state.get_agent_state(e)
            if st.is_pacman:
                continue
            p = game_state.get_agent_position(e) or self.likely_position(e)
            if p is not None:
                ghosts.append(p)
        best, best_key = None, None
        for b, a in self.across.items():
            far = min((self.dist(a, g) for g in ghosts), default=0)
            key = (far, -self.dist(pos, b))
            if best_key is None or key > best_key:
                best, best_key = b, key
        return best

    def track_progress(self, pos, me, food, going_home):
        """Count turns without progress towards the current objective."""
        if going_home:
            key, metric = ('home', me.num_carrying), self.dist_home.get(pos, 0)
        else:
            key = ('food', me.num_carrying)
            metric = min((self.dist(pos, f) for f in food), default=0)
        if key != self.prog_key or self.prog_best is None or metric < self.prog_best:
            self.prog_key, self.prog_best, self.stall = key, metric, 0
        else:
            self.stall += 1

    def cross_from(self, game_state, border_cell, cost):
        """Walk to a border cell (staying home) and step across it."""
        pos = self.my_pos(game_state)
        if pos == border_cell and border_cell in self.across:
            return self.step_towards(game_state, self.across[border_cell])
        return self.astar_action(game_state, [border_cell], cost, allowed=self.home)

    def attack(self, game_state, carry_limit, force_return=False):
        me = game_state.get_agent_state(self.index)
        pos = self.my_pos(game_state)
        food = self.get_food(game_state).as_list()
        enemies = self.visible_enemies(game_state)
        returning = force_return or self.should_return(game_state, carry_limit, len(food))

        # 1) Scared ghost: only eat it in the specific cases of the strategy.
        for _, st, epos in enemies:
            if st.is_pacman or st.scared_timer <= 0:
                continue
            d = self.dist(pos, epos)
            can_get_home = self.dist_home.get(pos, 0) < st.scared_timer
            if d <= 1 or (st.scared_timer < EAT_SCARED_TIMER and d <= EAT_SCARED_DIST
                          and (not returning or not can_get_home)):
                action = self.step_towards(game_state, epos)
                if action is not None:
                    return action

        # 2) I'm still on our side (ghost, not scared) and an invader is close:
        #    eat it on the way, using the defender's minimax evaluation
        #    (which also keeps me from crossing while chasing).
        if not me.is_pacman and me.scared_timer == 0:
            invaders = sorted((self.dist(pos, p), i, p) for i, st, p in enemies
                              if st.is_pacman and self.dist(pos, p) <= HUNT_RADIUS)
            if invaders:
                _, idx, ipos = invaders[0]
                target = self.intercept_point(game_state, pos, ipos)
                action = self.search(game_state, [idx],
                                     self.defender_evaluation(game_state, [idx], target))
                if action is not None:
                    return action

        ghosts = [epos for _, st, epos in enemies
                  if not st.is_pacman and st.scared_timer <= 3]
        cost = self.attack_cost(ghosts, self.noise_danger(game_state))

        # 3) Stand-off breaker (generalised rule 2). If I make no progress for
        #    STALL_TURNS near the border (no food eaten, not closer to food,
        #    or not closer to home when I should go home), relocate: cross
        #    (or come back home) through the border cell farthest from the
        #    ghosts. Overrides the minimax unless a ghost is really close.
        ghost_near = any(self.dist(pos, g) <= DANGER_RADIUS for g in ghosts)
        self.track_progress(pos, me, food, returning or (ghost_near and me.num_carrying > 0))
        if self.stall >= STALL_TURNS and self.forced_entry is None and \
                self.dist_home.get(pos, 0) <= STALL_ZONE:
            self.forced_entry = self.choose_entry(game_state, pos)
            self.forced_until = self.turn + FORCED_TURNS
            self.prog_key = None
        if self.forced_entry is not None:
            if self.turn > self.forced_until:
                self.forced_entry = None
            else:
                if me.is_pacman:
                    action = self.astar_action(game_state, [self.forced_entry], cost)
                else:
                    action = self.cross_from(game_state, self.forced_entry, cost)
                if action is not None:
                    nxt = dict(self.neighbors[pos]).get(action, pos)
                    # Safety: never step next to a ghost on its side.
                    if nxt in self.home or all(self.dist(nxt, g) >= 2 for g in ghosts):
                        return action

        # 4) An enemy is close: adversarial search.
        threats = self.attacker_threats(me, pos, enemies)
        if threats:
            # A dangerous ghost close while carrying enough (weighted) food: go home.
            ghost_close = any(not game_state.get_agent_state(t).is_pacman for t in threats)
            go_home = returning or (ghost_close and sum(self.carried) >= GHOST_HOME_WEIGHT)
            action = self.search(game_state, threats,
                                 self.attacker_evaluation(game_state, threats, go_home))
            if action is not None:
                return action

        # 5) Otherwise plan a path with A*.
        if not me.is_pacman and not returning:
            # 5a) Nothing special around: go back in where I came out.
            if self.exit_cell is not None and self.forced_entry is None:
                entry = self.across.get(self.exit_cell)
                blocked = entry is None or any(self.dist(entry, g) <= DANGER_RADIUS for g in ghosts)
                if not blocked:
                    action = self.cross_from(game_state, self.exit_cell, cost)
                    if action is not None:
                        return action
                self.exit_cell = None

        if returning:
            goals = self.border
        else:
            goals = food
            if self.info()['mode'] == 'attack_both':
                mine = [f for f in food if self.in_half(f, self.half)]
                goals = mine or food
            if ghosts:
                goals = goals + self.get_capsules(game_state)
        action = self.astar_action(game_state, goals, cost)
        if action is None and not returning:
            action = self.astar_action(game_state, self.border, cost)
        return action

    def attacker_threats(self, me, pos, enemies):
        threats = []
        for i, st, epos in enemies:
            d = self.dist(pos, epos)
            if d > DANGER_RADIUS:
                continue
            if me.is_pacman:
                if not st.is_pacman and st.scared_timer <= 2:
                    threats.append((d, i))               # dangerous ghost
                elif st.is_pacman:
                    threats.append((d, i))               # may cross back and turn ghost
            elif me.scared_timer > 0 and st.is_pacman and d <= 3:
                threats.append((d, i))                   # it can eat me while I'm scared
        threats.sort()
        return [i for _, i in threats[:MAX_THREATS]]

    def attack_cost(self, ghosts, danger=None):
        """
        A* step cost for the attacker:
          + dead-end depth (heavier when a ghost is seen),
          + closeness to seen ghosts,
          + probability of an unseen ghost nearby (noisy distances),
          + re-visiting a recent cell when nothing is chasing me
            (not near the border: that is what the stall rule handles).
        """
        danger = danger or {}
        dw = DEAD_END_WEIGHT_DANGER if ghosts else DEAD_END_WEIGHT
        recent = set(self.recent) if not ghosts else set()

        def cost(cell):
            if cell in self.home:
                return 1
            c = 1 + dw * self.dead_end[cell]
            for g in ghosts:
                d = self.dist(cell, g)
                if d <= 1:
                    c += 1000
                elif d == 2:
                    c += 50
                elif d <= 4:
                    c += 10
            c += NOISE_WEIGHT * danger.get(cell, 0.0)
            if cell in recent and self.dist_home.get(cell, 0) > LOOP_BORDER_ZONE:
                c += LOOP_WEIGHT
            return c
        return cost

    def safe_capsule(self, game_state, threats):
        """
        Nearest capsule (within CAPSULE_RADIUS) that I reach strictly before
        every threatening enemy, so heading for it cannot get me caught on
        the way. None if there is no such capsule.
        """
        pos = self.my_pos(game_state)
        enemy_pos = [game_state.get_agent_position(t) for t in threats]
        enemy_pos = [p for p in enemy_pos if p is not None]
        best, best_d = None, None
        for cap in self.get_capsules(game_state):
            d = self.dist(pos, cap)
            if d > CAPSULE_RADIUS:
                continue
            if all(d < self.dist(p, cap) for p in enemy_pos) and (best_d is None or d < best_d):
                best, best_d = cap, d
        return best

    def attacker_evaluation(self, game_state, threats, returning):
        """Linear evaluation of a simulated state for the attacker."""
        root_score = self.get_score(game_state)
        root_caps = len(self.get_capsules(game_state))
        food_dist = self.bfs(self.get_food(game_state).as_list())
        capsule = self.safe_capsule(game_state, threats)

        # Going home under threat: aim for the border cells I reach before
        # every threatening ghost (a blocked exit is not "home").
        home_dist = self.dist_home
        if returning:
            pos0 = self.my_pos(game_state)
            ghost_pos = [game_state.get_agent_position(t) for t in threats
                         if not game_state.get_agent_state(t).is_pacman]
            ghost_pos = [g for g in ghost_pos if g is not None]
            if ghost_pos:
                safe = [b for b in self.border
                        if all(self.dist(pos0, b) < self.dist(g, b) for g in ghost_pos)]
                if safe:
                    home_dist = self.bfs(safe)

        def evaluate(state, eaten):
            if self.index in eaten:
                return -100000                           # I was eaten
            me = state.get_agent_state(self.index)
            pos = tuple(int(v) for v in me.get_position())
            value = 1000 * (self.get_score(state) - root_score)  # food deposited
            if returning:
                value -= 20 * home_dist.get(pos, self.dist_home.get(pos, 0))
                value += 50 * me.num_carrying
            else:
                value += 100 * me.num_carrying
                value -= 2 * food_dist.get(pos, 0)
            if len(self.get_capsules(state)) < root_caps:
                value += 3000 if capsule is not None else 300   # ghosts are scared now
            elif capsule is not None:
                value -= 40 * self.dist(pos, capsule)            # run TO the capsule
            if me.is_pacman:
                for t in threats:
                    st = state.get_agent_state(t)
                    tpos = st.get_position()
                    if tpos is None:
                        continue
                    dangerous = st.is_pacman or st.scared_timer <= 2
                    if dangerous:
                        d = self.dist(pos, tuple(int(v) for v in tpos))
                        value += 15 * min(d, 6)
                value -= 15 * self.dead_end[pos]
            return value
        return evaluate

    # ------------------------------------------------------------------ #
    # Defender                                                           #
    # ------------------------------------------------------------------ #
    def defend(self, game_state):
        info = self.info()
        pos = self.my_pos(game_state)
        half = self.half if info['mode'] == 'defend_both' else None

        # 1) Chase visible invaders.
        invaders = [(self.dist(pos, p), i, p) for i, st, p in self.visible_enemies(game_state)
                    if st.is_pacman and (half is None or self.in_half(p, half)
                                         or self.dist(pos, p) <= DANGER_RADIUS + 1)]
        if not invaders:
            self.chase_target = None
        if invaders:
            invaders.sort()
            d, idx, ipos = invaders[0]

            # Chase progress: has the distance to this invader gone down lately?
            if self.chase_target != idx:
                self.chase_target, self.chase_best, self.chase_stall = idx, d, 0
            elif d < self.chase_best:
                self.chase_best, self.chase_stall = d, 0
            else:
                self.chase_stall += 1

            # Is the invader heading home (its distance to the border went down)?
            home_d = self.dist_home.get(ipos, 0)
            prev_home_d = self.invader_home_d.get(idx)
            heading_home = prev_home_d is not None and home_d < prev_home_d
            self.invader_home_d = {idx: home_d}

            # Two defenders: the one closer to the invader chases, the other
            # one waits at its exit (pincer).
            me = game_state.get_agent_state(self.index)
            mate_waits_exit = False
            if info['mode'] == 'defend_both':
                mate = [i for i in self.get_team(game_state) if i != self.index][0]
                mate_pos = game_state.get_agent_position(mate)
                if mate_pos is not None:
                    mate_d = self.dist(mate_pos, ipos)
                    i_am_far = d > mate_d or (d == mate_d and self.index > mate)
                    mate_waits_exit = not i_am_far
                    if i_am_far and me.scared_timer == 0 and d > 2:
                        return self.go_to_exit(game_state, pos, ipos)

            # Invader carrying a lot, or chase going nowhere: wait at the
            # border cell it will use to escape. While it is not heading home
            # the wait is limited (a greedy invader may never go home and keep
            # eating); while it is heading home we keep waiting.
            if not mate_waits_exit and me.scared_timer == 0 and d > 2:
                carrying = game_state.get_agent_state(idx).num_carrying
                if carrying >= CUTOFF_CARRY or self.chase_stall >= CHASE_STALL_TURNS:
                    if not heading_home:
                        self.exit_wait += 1
                    if self.exit_wait > EXIT_WAIT_TURNS:
                        self.chase_stall = 0                     # give up, chase again
                        if self.exit_wait > 2 * EXIT_WAIT_TURNS:
                            self.exit_wait = 0                   # next cycle may wait again
                    else:
                        return self.go_to_exit(game_state, pos, ipos)
                else:
                    self.exit_wait = 0

            # Same speed means chasing from behind never catches: aim for the
            # cell where we can intercept the invader's predicted path instead.
            target = self.intercept_point(game_state, pos, ipos)
            if d <= DANGER_RADIUS + 1:
                targets = [i for _, i, _ in invaders[:MAX_THREATS]]
                action = self.search(game_state, targets,
                                     self.defender_evaluation(game_state, targets, target))
                if DEBUG: print('   chase-search', targets, ipos, target, action)
                if action is not None:
                    return action
            action = self.astar_action(game_state, [target], allowed=self.home)
            if action is not None:
                return action

        # 2) A dot of ours vanished: go and check that zone.
        vanished = info['vanished']
        if vanished is not None and vanished != self.handled_vanish and self.in_half(vanished[0], half):
            spot = vanished[0]
            if pos == spot:
                self.handled_vanish = vanished
                self.focus_center = spot
                self.focus_until = self.turn + FOCUS_MOVES
            else:
                action = self.astar_action(game_state, [spot], allowed=self.home)
                if action is not None:
                    return action
                self.handled_vanish = vanished

        # 3) Patrol: rotate through the dots closest to the border.
        points = self.patrol_points(game_state, half)
        if not points:
            return None
        target = points[self.patrol_idx % len(points)]
        if pos == target:
            self.patrol_idx += 1
            target = points[self.patrol_idx % len(points)]
        if DEBUG: print('   patrol', points, target)
        return self.astar_action(game_state, [target], allowed=self.home)

    def go_to_exit(self, game_state, pos, ipos):
        exit_cell = self.invader_exit(pos, ipos)
        if pos == exit_cell:
            return Directions.STOP
        return self.astar_action(game_state, [exit_cell], allowed=self.home)

    def invader_exit(self, my_pos, ipos):
        """
        Border cell the invader will most likely use to go home: the closest
        one to it that I can reach first. If I can't beat it to any, the one
        where I arrive with the smallest delay.
        """
        def key(b):
            mine, its = self.dist(my_pos, b), self.dist(ipos, b)
            return (0 if mine <= its else 1, its if mine <= its else mine - its)
        return min(self.border, key=key)

    def predict_invader_path(self, game_state, ipos, steps=20):
        """Model the invader as greedy: it walks to the nearest of our dots."""
        food = set(self.get_food_you_are_defending(game_state).as_list())
        path, cur = [], ipos
        while len(path) < steps and food:
            dmap = self.bfs(food)
            if cur not in dmap:
                break
            if dmap[cur] == 0:
                food.discard(cur)
                continue
            cur = min((n for _, n in self.neighbors[cur]), key=lambda n: dmap.get(n, 9999))
            path.append(cur)
        return path

    def intercept_point(self, game_state, my_pos, ipos):
        """First cell of the predicted path that I can reach no later than the invader."""
        for t, cell in enumerate(self.predict_invader_path(game_state, ipos), start=1):
            if cell in self.home and self.dist(my_pos, cell) <= t:
                return cell
        return ipos

    def patrol_points(self, game_state, half):
        food = [f for f in self.get_food_you_are_defending(game_state).as_list()
                if self.in_half(f, half)]
        if self.focus_center is not None and self.turn < self.focus_until:
            points = sorted(food, key=lambda f: self.dist(f, self.focus_center))[:3]
        else:
            points = sorted(food, key=lambda f: self.dist_home.get(f, 0))[:PATROL_K]
        if not points:
            border = [b for b in self.border if self.in_half(b, half)] or self.border
            points = border[::3] or border
        return sorted(points, key=lambda p: p[1])     # stable order for rotation

    def defender_evaluation(self, game_state, targets, intercept=None):
        """Linear evaluation of a simulated state for the defender."""
        root_score = self.get_score(game_state)

        def evaluate(state, eaten):
            if self.index in eaten:
                return -100000                           # I was eaten (scared)
            me = state.get_agent_state(self.index)
            pos = tuple(int(v) for v in me.get_position())
            # The invader got home with food: our score went down.
            value = 2000 * min(0, self.get_score(state) - root_score)
            if me.is_pacman:
                value -= DEFENSE_CROSS_COST              # never cross while defending
            scared = me.scared_timer > 0
            for t in targets:
                st = state.get_agent_state(t)
                tpos = st.get_position()
                if tpos is None:
                    continue
                if t in eaten:
                    value += 50000                       # invader eaten
                    continue
                tpos = tuple(int(v) for v in tpos)
                d = self.dist(pos, tpos)
                if scared:
                    if d <= 1:
                        value -= 5000
                    value -= 20 * abs(d - 2)             # keep some distance
                else:
                    value -= 20 * d
                    value -= 10 * st.num_carrying
            if not scared and intercept is not None:
                value -= 10 * self.dist(pos, intercept)
            return value
        return evaluate


class AttackerAgent(ContestAgent):
    BASE_ROLE = 'attacker'


class DefenderAgent(ContestAgent):
    BASE_ROLE = 'defender'
