//! Physics Bomberman: constants, configuration, state and start layout.
//! Positions are integer quarter pixels (qpx), x along columns and y along rows.

use crate::game::{Rng, A, ITEM_AMMO, ITEM_RANGE, NO_ITEM, PASSAGE, RIGID, WOOD};

pub const CELL: i32 = 64; // 16 px
pub const BOMBER_HALF: i32 = 24; // a 12 x 12 px box
pub const BOMB_HALF: i32 = CELL / 2;
pub const SPEED: i32 = 8; // 2 px per tick
pub const ALIGN: i32 = 8; // corner slide, 2 px per tick
pub const KICK_SPEED: i32 = 24; // 6 px per tick
pub const KICK_LINE: i32 = 16; // a kick needs the bomber within 4 px of the bomb's line
pub const ROLL: i32 = 4; // a stopped bomb rolls to its cell centre at 1 px per tick
pub const KNOCK_SPEED: i32 = 16; // 4 px per tick
pub const KNOCK_RADIUS: i32 = 2 * CELL;
pub const TICKS_PER_STEP: i32 = 2;

#[derive(Clone, Debug)]
pub struct Config {
    pub size: usize,
    pub fuse: i32,
    pub flame_life: i8,
    pub start_ammo: i8,
    pub start_range: i8,
    pub max_ammo: i8,
    pub max_range: i8,
    pub wood_prob: f64,
    pub item_prob: f64,
    pub max_ticks: i32,
    /// Every bomber against every other: the game ends when one bomber or none is left. Off: two
    /// teams (game::TEAM), as in the training data.
    pub free_for_all: bool,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            size: 15,
            fuse: 50,
            flame_life: 10,
            start_ammo: 1,
            start_range: 2,
            max_ammo: 4,
            max_range: 6,
            wood_prob: 0.55,
            item_prob: 0.5,
            max_ticks: 1800,
            free_for_all: false,
        }
    }
}

impl Config {
    pub fn grid(&self) -> usize {
        self.size + 2
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Bomb {
    pub x: i32,
    pub y: i32,
    pub vx: i32,
    pub vy: i32,
    pub fuse: i32,
    pub range: i8,
    pub owner: i8,
    /// Bombers that overlapped the bomb when it was placed and have not left it yet.
    pub pass: [bool; A],
    /// Caught by fire: explodes on the next tick.
    pub lit: bool,
}

impl Bomb {
    pub fn moving(&self) -> bool {
        self.vx != 0 || self.vy != 0
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct State {
    pub g: usize,
    pub board: Vec<i8>,
    pub items: Vec<i8>,
    pub flame_life: Vec<i8>,
    /// Bit i set: bomber i's blast made the fire on this cell.
    pub flame_owner: Vec<u8>,
    pub bombs: Vec<Bomb>,
    pub pos: [[i32; 2]; A],
    /// Knockback velocity in qpx per tick.
    pub push: [[i32; 2]; A],
    pub alive: [bool; A],
    pub ammo: [i8; A],
    pub max_ammo: [i8; A],
    pub range: [i8; A],
    pub facing: [i8; A],
    pub tick: i32,
}

pub fn centre(r: usize, c: usize) -> [i32; 2] {
    [c as i32 * CELL + CELL / 2, r as i32 * CELL + CELL / 2]
}

/// Row and column of the cell that holds the point.
pub fn cell_of(p: [i32; 2]) -> (usize, usize) {
    ((p[1] / CELL) as usize, (p[0] / CELL) as usize)
}

pub fn spawn_cells(size: usize) -> [(usize, usize); A] {
    [(1, 1), (1, size), (size, size), (size, 1)]
}

pub fn reset(cfg: &Config, rng: &mut Rng) -> State {
    let g = cfg.grid();
    let mut board = crate::game::fixed_board_g(g);
    let mut safe = vec![false; g * g];
    for (r, c) in spawn_cells(cfg.size) {
        for (dr, dc) in [(0i32, 0i32), (-1, 0), (1, 0), (0, -1), (0, 1)] {
            safe[(r as i32 + dr) as usize * g + (c as i32 + dc) as usize] = true;
        }
    }
    let mut items = vec![NO_ITEM; g * g];
    for i in 0..g * g {
        if board[i] == PASSAGE && !safe[i] && rng.f64() < cfg.wood_prob {
            board[i] = WOOD;
            if rng.f64() < cfg.item_prob {
                items[i] = if rng.f64() < 0.5 {
                    ITEM_AMMO
                } else {
                    ITEM_RANGE
                };
            }
        }
    }
    debug_assert!(board
        .iter()
        .all(|&b| b == PASSAGE || b == RIGID || b == WOOD));
    State {
        g,
        board,
        items,
        flame_life: vec![0; g * g],
        flame_owner: vec![0; g * g],
        bombs: Vec::new(),
        pos: spawn_cells(cfg.size).map(|(r, c)| centre(r, c)),
        push: [[0; 2]; A],
        alive: [true; A],
        ammo: [cfg.start_ammo; A],
        max_ammo: [cfg.start_ammo; A],
        range: [cfg.start_range; A],
        facing: [crate::game::DOWN; A],
        tick: 0,
    }
}
