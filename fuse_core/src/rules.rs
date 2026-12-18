//! One tick of physics Bomberman, in this order: place bombs (first tick of a step only), move
//! bombers, kicks, slide bombs, fire ages, fuses and blasts, knockback, deaths, items, the end.

use crate::game::{
    A, BOMB, DOWN, ITEM_AMMO, ITEM_RANGE, LEFT, NO_ITEM, PASSAGE, RIGHT, TEAM, UP, WOOD,
};
use crate::state::*;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Events {
    pub died: [bool; A],
    /// Bit mask of the owners whose fire killed the bomber.
    pub killer: [u8; A],
    pub picked: [i8; A],
    pub kicks: [i32; A],
    pub done: bool,
    /// Winning team, -1 for no winner, a draw or a free-for-all.
    pub winner: i8,
}

fn dir_of(action: i8) -> (i32, i32) {
    match action {
        UP => (0, -1),
        DOWN => (0, 1),
        LEFT => (-1, 0),
        RIGHT => (1, 0),
        _ => (0, 0),
    }
}

fn overlap(a: [i32; 2], ha: i32, b: [i32; 2], hb: i32) -> bool {
    (a[0] - b[0]).abs() < ha + hb && (a[1] - b[1]).abs() < ha + hb
}

/// Does a box of half size `half` at `p` cover a wall or wood cell?
fn hits_cells(s: &State, p: [i32; 2], half: i32) -> bool {
    let (r0, r1) = ((p[1] - half) / CELL, (p[1] + half - 1) / CELL);
    let (c0, c1) = ((p[0] - half) / CELL, (p[0] + half - 1) / CELL);
    (r0..=r1).any(|r| (c0..=c1).any(|c| s.board[r as usize * s.g + c as usize] != PASSAGE))
}

enum Hit {
    Free,
    Solid,
    Bomb(usize),
}

fn bomber_hit(s: &State, i: usize, p: [i32; 2]) -> Hit {
    if hits_cells(s, p, BOMBER_HALF) {
        return Hit::Solid;
    }
    match s
        .bombs
        .iter()
        .position(|b| !b.pass[i] && overlap(p, BOMBER_HALF, [b.x, b.y], BOMB_HALF))
    {
        Some(j) => Hit::Bomb(j),
        None => Hit::Free,
    }
}

/// Move bomber i by `dist` qpx along `axis` (0 = x, 1 = y), one qpx at a time. Returns the
/// bomb that blocked it, if any, and whether anything blocked it.
fn slide_bomber(s: &mut State, i: usize, axis: usize, dist: i32) -> (Option<usize>, bool) {
    for _ in 0..dist.abs() {
        let mut p = s.pos[i];
        p[axis] += dist.signum();
        match bomber_hit(s, i, p) {
            Hit::Free => s.pos[i] = p,
            Hit::Solid => return (None, true),
            Hit::Bomb(j) => return (Some(j), true),
        }
    }
    (None, false)
}

/// Moves bomber i; returns a kick it asks for: (bomb, axis, speed).
fn move_bomber(s: &mut State, i: usize, action: i8) -> Option<(usize, usize, i32)> {
    let mut kick = None;
    let (dx, dy) = dir_of(action);
    if dx != 0 || dy != 0 {
        s.facing[i] = action;
        // Corner slide: move toward the centre line of the row (moving along x) or column.
        let perp = if dx != 0 { 1 } else { 0 };
        let line = s.pos[i][perp] / CELL * CELL + CELL / 2;
        let off = (line - s.pos[i][perp]).clamp(-ALIGN, ALIGN);
        slide_bomber(s, i, perp, off);
    }
    for axis in 0..2 {
        let walk = if axis == 0 { dx } else { dy } * SPEED;
        let dist = walk + s.push[i][axis];
        if dist == 0 {
            continue;
        }
        let (bomb, blocked) = slide_bomber(s, i, axis, dist);
        if blocked {
            s.push[i][axis] = 0;
        }
        if let Some(j) = bomb {
            let other = 1 - axis;
            let b = &s.bombs[j];
            let ahead = (b.pos(axis) - s.pos[i][axis]).signum() == walk.signum();
            if walk != 0
                && ahead
                && !b.moving()
                && [b.x, b.y] == centre_of(b)
                && (b.pos(other) - s.pos[i][other]).abs() <= KICK_LINE
            {
                kick = Some((j, axis, walk.signum() * KICK_SPEED));
            }
        }
    }
    for axis in 0..2 {
        s.push[i][axis] -= s.push[i][axis].signum();
    }
    kick
}

/// Kicks apply only to a bomb that exactly one bomber kicks in this tick.
fn apply_kicks(s: &mut State, asks: &[Option<(usize, usize, i32)>; A], ev: &mut Events) {
    for i in 0..A {
        let Some((j, axis, v)) = asks[i] else {
            continue;
        };
        if asks
            .iter()
            .filter(|a| a.is_some_and(|(k, _, _)| k == j))
            .count()
            == 1
        {
            set_speed(&mut s.bombs[j], axis, v);
            ev.kicks[i] += 1;
        }
    }
}

fn centre_of(b: &Bomb) -> [i32; 2] {
    let (r, c) = cell_of([b.x, b.y]);
    centre(r, c)
}

fn set_speed(b: &mut Bomb, axis: usize, v: i32) {
    if axis == 0 {
        b.vx = v;
    } else {
        b.vy = v;
    }
}

impl Bomb {
    fn pos(&self, axis: usize) -> i32 {
        if axis == 0 {
            self.x
        } else {
            self.y
        }
    }

    fn speed(&self, axis: usize) -> i32 {
        if axis == 0 {
            self.vx
        } else {
            self.vy
        }
    }
}

enum BombHit {
    Free,
    Solid,
    Bomb(usize),
    Bomber,
}

fn bomb_hit(s: &State, j: usize, p: [i32; 2]) -> BombHit {
    if hits_cells(s, p, BOMB_HALF) {
        return BombHit::Solid;
    }
    let near =
        |k: &usize| *k != j && overlap(p, BOMB_HALF, [s.bombs[*k].x, s.bombs[*k].y], BOMB_HALF);
    if let Some(k) = (0..s.bombs.len()).find(near) {
        return BombHit::Bomb(k);
    }
    let pass = s.bombs[j].pass;
    if (0..A).any(|i| s.alive[i] && !pass[i] && overlap(p, BOMB_HALF, s.pos[i], BOMBER_HALF)) {
        return BombHit::Bomber;
    }
    BombHit::Free
}

/// Move bomb j up to `n` qpx along `axis` in direction `dir`; returns what stopped it.
fn advance_bomb(s: &mut State, j: usize, axis: usize, dir: i32, n: i32) -> BombHit {
    for _ in 0..n {
        let mut p = [s.bombs[j].x, s.bombs[j].y];
        p[axis] += dir;
        match bomb_hit(s, j, p) {
            BombHit::Free => {
                s.bombs[j].x = p[0];
                s.bombs[j].y = p[1];
            }
            hit => return hit,
        }
    }
    BombHit::Free
}

/// Slide every bomb one tick. Speeds change only after all bombs moved, and a swap given to
/// a bomb overrides its own result. Which bombs touch can depend on the bomb order (they move
/// one after the other); the speeds after a given set of hits do not.
fn slide_bombs(s: &mut State) {
    let mut speeds: Vec<[i32; 2]> = s.bombs.iter().map(|b| [b.vx, b.vy]).collect();
    let mut swaps: Vec<(usize, usize, usize, i32)> = Vec::new(); // (hitter, hit, axis, speed)
    for j in 0..s.bombs.len() {
        let (vx, vy) = (s.bombs[j].vx, s.bombs[j].vy);
        if vx == 0 && vy == 0 {
            // At rest off a cell centre (after friction): roll to the centre of its cell.
            let (r, c) = cell_of([s.bombs[j].x, s.bombs[j].y]);
            let [cx, cy] = centre(r, c);
            let (axis, off) = if s.bombs[j].x != cx {
                (0, cx - s.bombs[j].x)
            } else {
                (1, cy - s.bombs[j].y)
            };
            if off != 0 {
                advance_bomb(s, j, axis, off.signum(), off.abs().min(ROLL));
            }
            continue;
        }
        let (axis, v) = if vx != 0 { (0, vx) } else { (1, vy) };
        let other = 1 - axis;
        speeds[j][axis] = match advance_bomb(s, j, axis, v.signum(), v.abs()) {
            BombHit::Free => v - v.signum(), // friction
            BombHit::Solid => -v / 2,        // bounce at half speed, rounded toward zero
            BombHit::Bomber => 0,
            BombHit::Bomb(k) => {
                let kb = &s.bombs[k];
                // A bomb off the line (rolling, or moving across it) counts as a wall.
                let same_line = kb.pos(other) == s.bombs[j].pos(other) && kb.speed(other) == 0;
                if same_line {
                    swaps.push((j, k, axis, v));
                    kb.speed(axis)
                } else {
                    -v / 2
                }
            }
        };
    }
    // Bounces first (a bomb hit by two bombs at once is a wall for both), then the received
    // swaps, so a bomb's final speed does not depend on the order of these writes.
    let hits = |k: usize| swaps.iter().filter(|w| w.1 == k).count();
    for &(j, k, axis, v) in &swaps {
        if hits(k) > 1 {
            speeds[j][axis] = -v / 2;
        }
    }
    for &(_, k, axis, v) in &swaps {
        if hits(k) == 1 {
            speeds[k] = [0, 0];
            speeds[k][axis] = v;
        }
    }
    for (b, [vx, vy]) in s.bombs.iter_mut().zip(speeds) {
        b.vx = vx;
        b.vy = vy;
    }
}

fn place_bombs(s: &mut State, actions: &[i8; A]) {
    for i in 0..A {
        let (r, c) = cell_of(s.pos[i]);
        let [x, y] = centre(r, c);
        let taken = s
            .bombs
            .iter()
            .any(|b| overlap([b.x, b.y], BOMB_HALF, [x, y], BOMB_HALF));
        if !s.alive[i] || actions[i] != BOMB || s.ammo[i] == 0 || taken {
            continue;
        }
        let pass = std::array::from_fn(|k| {
            s.alive[k] && overlap([x, y], BOMB_HALF, s.pos[k], BOMBER_HALF)
        });
        s.bombs.push(Bomb {
            x,
            y,
            vx: 0,
            vy: 0,
            fuse: 0,
            range: s.range[i],
            owner: i as i8,
            pass,
            lit: false,
        });
        s.ammo[i] -= 1;
    }
}

/// Cells of one blast: the centre, then up to `range` cells each way; pillars stop the fire,
/// wood burns and stops it, a cell that holds a bomb centre catches fire and stops it.
fn blast_cells(s: &State, r: usize, c: usize, range: i8, bomb_cells: &[usize]) -> Vec<usize> {
    let mut cells = vec![r * s.g + c];
    for (dr, dc) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
        for k in 1..=range as i32 {
            let cell = (r as i32 + dr * k) as usize * s.g + (c as i32 + dc * k) as usize;
            match s.board[cell] {
                PASSAGE if bomb_cells.contains(&cell) => {
                    cells.push(cell);
                    break;
                }
                PASSAGE => cells.push(cell),
                WOOD => {
                    cells.push(cell);
                    break;
                }
                _ => break,
            }
        }
    }
    cells
}

fn explode(s: &mut State, cfg: &Config) {
    for f in 0..s.flame_life.len() {
        if s.flame_life[f] > 0 {
            s.flame_life[f] -= 1;
            if s.flame_life[f] == 0 {
                s.flame_owner[f] = 0;
            }
        }
    }
    for b in s.bombs.iter_mut().filter(|b| !b.lit) {
        b.fuse += 1;
    }
    let (now, rest): (Vec<Bomb>, Vec<Bomb>) = std::mem::take(&mut s.bombs)
        .into_iter()
        .partition(|b| b.lit || b.fuse >= cfg.fuse);
    s.bombs = rest;
    let bomb_cells: Vec<usize> = now
        .iter()
        .chain(&s.bombs)
        .map(|b| {
            let (r, c) = cell_of([b.x, b.y]);
            r * s.g + c
        })
        .collect();
    let mut burned = Vec::new();
    for b in &now {
        let (r, c) = cell_of([b.x, b.y]);
        for cell in blast_cells(s, r, c, b.range, &bomb_cells) {
            s.flame_life[cell] = cfg.flame_life;
            s.flame_owner[cell] |= 1 << b.owner;
            if s.board[cell] == WOOD {
                burned.push(cell);
            } else {
                s.items[cell] = NO_ITEM;
            }
        }
        let o = b.owner as usize;
        s.ammo[o] = (s.ammo[o] + 1).min(s.max_ammo[o]);
    }
    for cell in burned {
        s.board[cell] = PASSAGE;
    }
    for b in &now {
        for i in 0..A {
            let d = [s.pos[i][0] - b.x, s.pos[i][1] - b.y];
            let (r, c) = cell_of(s.pos[i]);
            let near = d[0].abs().max(d[1].abs()) <= KNOCK_RADIUS;
            if !s.alive[i] || !near || s.flame_life[r * s.g + c] > 0 || d == [0, 0] {
                continue;
            }
            // Pushes from one tick add; on a tie the push is horizontal.
            if d[0].abs() >= d[1].abs() {
                s.push[i][0] += d[0].signum() * KNOCK_SPEED;
            } else {
                s.push[i][1] += d[1].signum() * KNOCK_SPEED;
            }
        }
    }
    for b in s.bombs.iter_mut() {
        let (r, c) = cell_of([b.x, b.y]);
        b.lit |= s.flame_life[r * s.g + c] > 0;
    }
}

/// Advance one tick. `first`: the first tick of a step, the only one that places bombs.
pub fn tick(s: &mut State, actions: &[i8; A], first: bool, cfg: &Config) -> Events {
    let mut ev = Events {
        winner: -1,
        ..Default::default()
    };
    if first {
        place_bombs(s, actions);
    }
    let mut asks = [None; A];
    for i in 0..A {
        if s.alive[i] {
            let walk = if actions[i] == BOMB { 0 } else { actions[i] };
            asks[i] = move_bomber(s, i, walk);
        }
    }
    apply_kicks(s, &asks, &mut ev);
    slide_bombs(s);
    explode(s, cfg);
    for i in 0..A {
        let (r, c) = cell_of(s.pos[i]);
        let cell = r * s.g + c;
        if s.alive[i] && s.flame_life[cell] > 0 {
            s.alive[i] = false;
            ev.died[i] = true;
            ev.killer[i] = s.flame_owner[cell];
        }
        if s.alive[i] && s.board[cell] == PASSAGE && s.items[cell] != NO_ITEM {
            let item = s.items[cell];
            if item == ITEM_AMMO && s.max_ammo[i] < cfg.max_ammo {
                s.max_ammo[i] += 1;
                s.ammo[i] += 1;
            } else if item == ITEM_RANGE && s.range[i] < cfg.max_range {
                s.range[i] += 1;
            }
            s.items[cell] = NO_ITEM;
            ev.picked[i] = item;
        }
    }
    let pos = s.pos;
    for b in s.bombs.iter_mut() {
        for i in 0..A {
            b.pass[i] &= overlap(pos[i], BOMBER_HALF, [b.x, b.y], BOMB_HALF);
        }
    }
    s.tick += 1;
    if cfg.free_for_all {
        ev.done = s.alive.iter().filter(|&&a| a).count() <= 1 || s.tick >= cfg.max_ticks;
        return ev;
    }
    let team_alive = |t| (0..A).any(|i| TEAM[i] == t && s.alive[i]);
    let (a0, a1) = (team_alive(0), team_alive(1));
    ev.done = !a0 || !a1 || s.tick >= cfg.max_ticks;
    if a0 != a1 {
        ev.winner = if a0 { 0 } else { 1 };
    }
    ev
}

/// One step: the same actions for TICKS_PER_STEP ticks, stopping at the end of the game.
pub fn step(s: &mut State, actions: &[i8; A], cfg: &Config) -> Events {
    let mut all = Events {
        winner: -1,
        ..Default::default()
    };
    for t in 0..TICKS_PER_STEP {
        let ev = tick(s, actions, t == 0, cfg);
        for i in 0..A {
            all.died[i] |= ev.died[i];
            all.killer[i] |= ev.killer[i];
            all.kicks[i] += ev.kicks[i];
            if ev.picked[i] != NO_ITEM {
                all.picked[i] = ev.picked[i];
            }
        }
        all.done = ev.done;
        all.winner = ev.winner;
        if ev.done {
            break;
        }
    }
    all
}
