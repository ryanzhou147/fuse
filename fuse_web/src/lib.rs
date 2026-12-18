//! The game side of the in-browser demo (site/play): one live game of physics Bomberman with the
//! rule bots (as `fuse_core.bots`), the corner-help test of `LiveGame._moves`, and the true arena
//! of the newest latent (as `bomberwm.env.views.draw_arena`), behind a small C ABI for
//! site/play/game.js. The page holds one game at a time.

use fuse_core::bots::{bot_actions, live_style, Style};
use fuse_core::game::{Rng, A, DOWN, LEFT, PASSAGE, RIGHT, RIGID, STOP, UP, WOOD};
use fuse_core::rules::tick;
use fuse_core::state::{reset, Config, State, TICKS_PER_STEP};
use std::cell::RefCell;

pub const TILE: usize = 16;
const QPX: i32 = 4;
const FUSE_LOOKS: i32 = 10; // views.py FUSE_LOOKS
const MAX_BOMBS: usize = 16; // the bomb slots of a replay frame (python.rs)
const DIRECTIONS: [(i32, i32); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)]; // grid.py
                                                                        // sprites.py ground codes
const FLOOR: usize = 0;
const FLOOR_SHADOW: usize = 1;
const PILLAR: usize = 2;
const WALL: usize = 3;
const BRICK: usize = 4;

pub struct Live {
    cfg: Config,
    seed: u64,
    styles: [Style; A],
    state: State,
    steps: u64,
    pub done: bool,
    /// The rule bots' actions for the next step.
    pub bots: [i8; A],
    /// The 2 ticks of the newest latent; a game can end on its first tick.
    pub frames: [State; 2],
}

impl Live {
    pub fn new(seed: u64) -> Self {
        let cfg = Config {
            free_for_all: true, // live play: every bomber against every other
            ..Config::default()
        };
        let state = reset(&cfg, &mut Rng::new(seed, 0));
        let mut rng = Rng::new(seed, 1);
        let styles = std::array::from_fn(|_| live_style(&mut rng));
        let mut g = Live {
            frames: [state.clone(), state.clone()],
            cfg,
            seed,
            styles,
            state,
            steps: 0,
            done: false,
            bots: [STOP; A],
        };
        g.bots = g.next_bots();
        g
    }

    fn next_bots(&self) -> [i8; A] {
        // A new stream per step: the same game state always gets the same bot actions.
        let mut rng = Rng::new(self.seed, 2 + self.steps);
        bot_actions(&self.state, &self.cfg, &self.styles, &mut rng)
    }

    /// One step of 2 ticks; returns whether the game is over: the clock ran out. One bomber or none
    /// left does not end it here, so the page can show the blast that decided the round.
    pub fn step(&mut self, act: [i8; A]) -> bool {
        assert!(!self.done, "the game is over");
        for t in 0..TICKS_PER_STEP as usize {
            tick(&mut self.state, &act, t == 0, &self.cfg);
            self.frames[t] = self.state.clone();
            if self.state.tick >= self.cfg.max_ticks {
                self.done = true;
                self.frames[1] = self.state.clone();
                break;
            }
        }
        self.steps += 1;
        self.bots = if self.done {
            [STOP; A]
        } else {
            self.next_bots()
        };
        self.done
    }

    /// LiveGame._moves: does bomber `seat` move in the direction of `want` on each of 2 steps
    /// after n steps of `lead`, while the others play this step's bot actions?
    pub fn moves(&self, seat: usize, lead: i8, n: usize, want: i8) -> bool {
        let mut s = self.state.clone();
        let mut at = vec![s.pos[seat]];
        let mut row = self.bots;
        for k in 0..n + 2 {
            row[seat] = if k < n { lead } else { want };
            for t in 0..TICKS_PER_STEP as usize {
                let last = k == n + 1 && t + 1 == TICKS_PER_STEP as usize;
                if tick(&mut s, &row, t == 0, &self.cfg).done && !last {
                    return false; // the game ends inside the plan
                }
            }
            at.push(s.pos[seat]);
        }
        let (axis, sign) = match want {
            UP => (1, -1),
            DOWN => (1, 1),
            LEFT => (0, -1),
            RIGHT => (0, 1),
            _ => return false,
        };
        (n..n + 2).all(|k| (at[k + 1][axis] - at[k][axis]) * sign > 0)
    }

    /// The true arena of frame f of the newest latent, (S, S, 3) RGB into `out`.
    pub fn render(&self, f: usize, atlas: &Atlas, out: &mut [u8]) {
        draw_arena(&self.frames[f], &self.cfg, atlas, out);
    }
}

/// The sprite atlases from tools/export_web.py: ground RGB, the others RGBA with index 0 empty.
pub struct Atlas<'a> {
    pub ground: &'a [u8],
    pub item: &'a [u8],
    pub flame: &'a [u8],
    pub bomb: &'a [u8],
    pub agent: &'a [u8],
}

const RGB: usize = TILE * TILE * 3;
const RGBA: usize = TILE * TILE * 4;

/// Draw RGBA sprite `idx` of `atl` with its top left at (top, left) px, clipped to the image.
fn paste(img: &mut [u8], side: usize, atl: &[u8], idx: usize, top: i32, left: i32) {
    let sprite = &atl[idx * RGBA..(idx + 1) * RGBA];
    for y in 0..TILE as i32 {
        for x in 0..TILE as i32 {
            let (iy, ix) = (top + y, left + x);
            let p = (y as usize * TILE + x as usize) * 4;
            if iy < 0 || ix < 0 || iy >= side as i32 || ix >= side as i32 || sprite[p + 3] == 0 {
                continue;
            }
            let o = (iy as usize * side + ix as usize) * 3;
            img[o..o + 3].copy_from_slice(&sprite[p..p + 3]);
        }
    }
}

/// views.draw_arena for one frame: the cells in layers (ground, item, flame), then the bombs in
/// slot order and the live bombers from the top down, at their pixel positions.
pub fn draw_arena(s: &State, cfg: &Config, atlas: &Atlas, img: &mut [u8]) {
    let g = s.g;
    let side = g * TILE;
    let solid = |r: usize, c: usize| s.board[r * g + c] != PASSAGE;
    let burning = |r: i32, c: i32| {
        r >= 0
            && c >= 0
            && r < g as i32
            && c < g as i32
            && s.flame_life[r as usize * g + c as usize] > 0
    };
    for r in 0..g {
        for c in 0..g {
            let cell = r * g + c;
            let ground = if r == 0 || c == 0 || r == g - 1 || c == g - 1 {
                WALL
            } else if s.board[cell] == WOOD {
                BRICK
            } else if s.board[cell] == RIGID {
                PILLAR
            } else if solid(r - 1, c) {
                FLOOR_SHADOW
            } else {
                FLOOR
            };
            let item = if s.board[cell] == PASSAGE {
                s.items[cell] as usize
            } else {
                0
            };
            let flame = if burning(r as i32, c as i32) {
                let conn: usize = DIRECTIONS
                    .iter()
                    .enumerate()
                    .map(|(k, (dr, dc))| (burning(r as i32 + dr, c as i32 + dc) as usize) << k)
                    .sum();
                let strong = (s.flame_life[cell] >= cfg.flame_life - 1) as usize;
                1 + (strong * 2 + ((s.tick / 2) % 2) as usize) * 16 + conn
            } else {
                0
            };
            for y in 0..TILE {
                for x in 0..TILE {
                    let o = ((r * TILE + y) * side + c * TILE + x) * 3;
                    let p = y * TILE + x;
                    let mut px = &atlas.ground[ground * RGB + p * 3..ground * RGB + p * 3 + 3];
                    for (atl, idx) in [(atlas.item, item), (atlas.flame, flame)] {
                        let q = idx * RGBA + p * 4;
                        if atl[q + 3] > 0 {
                            px = &atl[q..q + 3];
                        }
                    }
                    img[o..o + 3].copy_from_slice(px);
                }
            }
        }
    }
    let half = TILE as i32 / 2;
    for b in s.bombs.iter().take(MAX_BOMBS) {
        let left = if b.lit { 1 } else { cfg.fuse - b.fuse }; // ticks left, as python.rs
        let look = (-(-left * FUSE_LOOKS).div_euclid(cfg.fuse)).clamp(1, FUSE_LOOKS); // ceil
        let (pulse, spark) = ((s.tick / 4) % 2, (s.tick / 2) % 2);
        let idx = 1 + (look * 2 + pulse) * 2 + spark;
        let (x, y) = (b.x.div_euclid(QPX), b.y.div_euclid(QPX));
        paste(img, side, atlas.bomb, idx as usize, y - half, x - half);
    }
    let mut order: Vec<usize> = (0..A).filter(|&i| s.alive[i]).collect();
    order.sort_by_key(|&i| (s.pos[i][1], i)); // lower bombers in front
    for i in order {
        let idx = 1 + i * 4 + (s.facing[i] - UP) as usize;
        let (x, y) = (s.pos[i][0].div_euclid(QPX), s.pos[i][1].div_euclid(QPX));
        paste(img, side, atlas.agent, idx, y - half, x - half);
    }
}

// The C ABI for site/play/game.js: one game, the atlas bytes and the arena image in wasm memory.

thread_local! {
    static GAME: RefCell<Option<Live>> = const { RefCell::new(None) };
    static ATLAS: RefCell<(Vec<u8>, [usize; 5])> = const { RefCell::new((Vec::new(), [0; 5])) };
    static IMAGE: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

fn with_game<T>(f: impl FnOnce(&mut Live) -> T) -> T {
    GAME.with_borrow_mut(|g| f(g.as_mut().expect("new_game first")))
}

/// A buffer of n bytes for the atlas file; the page copies the file there, then calls set_atlas.
#[no_mangle]
pub extern "C" fn atlas_buffer(n: usize) -> *mut u8 {
    ATLAS.with_borrow_mut(|(buf, _)| {
        buf.resize(n, 0);
        buf.as_mut_ptr()
    })
}

/// The byte offsets of the ground, item, flame, bomb and agent atlases in the atlas buffer.
#[no_mangle]
pub extern "C" fn set_atlas(ground: usize, item: usize, flame: usize, bomb: usize, agent: usize) {
    ATLAS.with_borrow_mut(|(_, at)| *at = [ground, item, flame, bomb, agent]);
}

#[no_mangle]
pub extern "C" fn new_game(seed: u32) {
    GAME.with_borrow_mut(|g| *g = Some(Live::new(seed as u64)));
}

/// One step with the 4 actions (0 to 5); returns 1 when the game is over.
#[no_mangle]
pub extern "C" fn step(a0: i32, a1: i32, a2: i32, a3: i32) -> i32 {
    let act = [a0, a1, a2, a3].map(|a| a.clamp(0, 5) as i8);
    with_game(|g| g.step(act) as i32)
}

#[no_mangle]
pub extern "C" fn done() -> i32 {
    with_game(|g| g.done as i32)
}

#[no_mangle]
pub extern "C" fn bot(i: usize) -> i32 {
    with_game(|g| g.bots[i] as i32)
}

/// Bomber i's position at frame f of the newest latent, in qpx: axis 0 is x, 1 is y.
#[no_mangle]
pub extern "C" fn pos(f: usize, i: usize, axis: usize) -> i32 {
    with_game(|g| g.frames[f].pos[i][axis])
}

#[no_mangle]
pub extern "C" fn alive(f: usize, i: usize) -> i32 {
    with_game(|g| g.frames[f].alive[i] as i32)
}

#[no_mangle]
pub extern "C" fn moves(seat: usize, lead: i32, n: usize, want: i32) -> i32 {
    with_game(|g| g.moves(seat, lead as i8, n, want as i8) as i32)
}

/// The true arena of frame f of the newest latent: a pointer to (S, S, 3) RGB bytes.
#[no_mangle]
pub extern "C" fn render(f: usize) -> *const u8 {
    ATLAS.with_borrow(|(buf, at)| {
        let atlas = Atlas {
            ground: &buf[at[0]..],
            item: &buf[at[1]..],
            flame: &buf[at[2]..],
            bomb: &buf[at[3]..],
            agent: &buf[at[4]..],
        };
        IMAGE.with_borrow_mut(|img| {
            with_game(|g| {
                let side = g.frames[f].g * TILE;
                img.resize(side * side * 3, 0);
                g.render(f, &atlas, img);
            });
            img.as_ptr()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bots_and_frames_follow_the_steps() {
        let mut g = Live::new(5);
        let start = g.frames[1].clone();
        assert_eq!(start.tick, 0);
        let mut n = 0;
        while !g.step(g.bots) {
            n += 1;
            assert_eq!(g.frames[1].tick, 2 * n);
            assert_eq!(g.frames[0].tick, 2 * n - 1);
        }
        assert_eq!(g.bots, [STOP; A]);
        assert!(g.frames[1].tick >= g.frames[0].tick);
    }

    #[test]
    fn the_last_bomber_plays_on_until_the_clock() {
        let mut g = Live::new(5);
        assert!(g.cfg.free_for_all);
        g.state.alive[1..].fill(false); // one bomber is left
        assert!(!g.step(g.bots) && !g.done);
        g.state.tick = g.cfg.max_ticks - 1;
        assert!(g.step(g.bots));
    }

    #[test]
    fn a_bomber_walks_down_its_open_lane_but_not_into_the_wall() {
        let g = Live::new(0); // bomber 0 starts in the top left corner, the lanes around it open
        assert!(g.moves(0, DOWN, 0, DOWN));
        assert!(!g.moves(0, UP, 0, UP));
    }
}
