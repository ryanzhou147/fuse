//! Python functions for physics Bomberman: play games with the rule bots (stored as seeds,
//! styles and actions) and replay one game tick by tick for drawing.
//! shortcut: the default rules only; pass a config dict when other rules are needed.

use crate::bots::{bot_actions, live_style, sample_style, Style};
use crate::game::{Rng, A, NUM_ACTIONS, STOP};
use crate::rules::{step, tick, Events};
use crate::state::{reset, Config, State, TICKS_PER_STEP};
use numpy::{PyArray1, PyArrayMethods, PyReadonlyArray2, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;

/// Bomb slots in a replay frame: 4 bombers x at most 4 bombs.
const MAX_BOMBS: usize = 16;

/// The seed of game `k` of a run: replay starts from it.
fn game_seed(seed: u64, k: u64) -> u64 {
    seed.wrapping_mul(1_000_003).wrapping_add(k)
}

struct Played {
    actions: Vec<[i8; A]>,
    styles: [Style; A],
    ticks: i32,
    kicks: i32,
    winner: i8,
}

fn play_one(cfg: &Config, seed: u64) -> Played {
    let mut s = reset(cfg, &mut Rng::new(seed, 0));
    let mut rng = Rng::new(seed, 1);
    let styles = std::array::from_fn(|_| sample_style(&mut rng));
    let (mut actions, mut kicks) = (Vec::new(), 0);
    loop {
        let a = bot_actions(&s, cfg, &styles, &mut rng);
        let ev = step(&mut s, &a, cfg);
        actions.push(a);
        kicks += ev.kicks.iter().sum::<i32>();
        if ev.done {
            return Played {
                actions,
                styles,
                ticks: s.tick,
                kicks,
                winner: ev.winner,
            };
        }
    }
}

/// Play `games` games with the rule bots in parallel. Returns a dict: seeds (G,) u64,
/// offsets (G + 1,) into actions (steps, 4) i8, styles (G, 4, 4) f64 (epsilon, bomb_rate,
/// aggression, kick_rate), ticks, kicks and winner per game.
#[pyfunction]
pub fn play<'py>(py: Python<'py>, games: u64, seed: u64) -> PyResult<Bound<'py, PyDict>> {
    if games == 0 {
        return Err(PyValueError::new_err("games must be > 0"));
    }
    let cfg = Config::default();
    let seeds: Vec<u64> = (0..games).map(|k| game_seed(seed, k)).collect();
    let played: Vec<Played> = py.detach(|| seeds.par_iter().map(|&s| play_one(&cfg, s)).collect());
    let mut offsets = vec![0i64];
    let mut actions: Vec<i8> = Vec::new();
    for p in &played {
        actions.extend(p.actions.iter().flatten());
        offsets.push(offsets.last().unwrap() + p.actions.len() as i64);
    }
    let styles: Vec<f64> = played
        .iter()
        .flat_map(|p| {
            p.styles
                .iter()
                .flat_map(|s| [s.epsilon, s.bomb_rate, s.aggression as f64, s.kick_rate])
        })
        .collect();
    let steps = actions.len() / A;
    let out = PyDict::new(py);
    out.set_item("seeds", PyArray1::from_vec(py, seeds))?;
    out.set_item("offsets", PyArray1::from_vec(py, offsets))?;
    out.set_item(
        "actions",
        PyArray1::from_vec(py, actions).reshape([steps, A])?,
    )?;
    out.set_item(
        "styles",
        PyArray1::from_vec(py, styles).reshape([games as usize, A, 4])?,
    )?;
    out.set_item(
        "ticks",
        PyArray1::from_vec(py, played.iter().map(|p| p.ticks).collect()),
    )?;
    out.set_item(
        "kicks",
        PyArray1::from_vec(py, played.iter().map(|p| p.kicks).collect()),
    )?;
    out.set_item(
        "winner",
        PyArray1::from_vec(py, played.iter().map(|p| p.winner).collect()),
    )?;
    Ok(out)
}

/// Does this tick end the game? A free-for-all ends on the clock only, as fuse_web's Live: the page
/// plays on after one bomber or none is left, so the blast that decided the round shows.
fn ends(ev: &Events, s: &State, cfg: &Config) -> bool {
    ev.done && (!cfg.free_for_all || s.tick >= cfg.max_ticks)
}

#[derive(Default)]
struct Frames {
    board: Vec<i8>,
    items: Vec<i8>,
    flame_life: Vec<i8>,
    bx: Vec<i32>,
    by: Vec<i32>,
    bfuse: Vec<i32>,
    bmask: Vec<bool>,
    pos: Vec<i32>,
    alive: Vec<bool>,
    facing: Vec<i8>,
    tick: Vec<i32>,
}

impl Frames {
    fn record(&mut self, s: &State, cfg: &Config) {
        debug_assert!(s.bombs.len() <= MAX_BOMBS, "raise MAX_BOMBS with max_ammo");
        self.board.extend(&s.board);
        self.items.extend(&s.items);
        self.flame_life.extend(&s.flame_life);
        for m in 0..MAX_BOMBS {
            let b = s.bombs.get(m);
            self.bx.push(b.map_or(0, |b| b.x));
            self.by.push(b.map_or(0, |b| b.y));
            self.bfuse
                .push(b.map_or(0, |b| if b.lit { 1 } else { cfg.fuse - b.fuse }));
            self.bmask.push(b.is_some());
        }
        self.pos.extend(s.pos.iter().flatten());
        self.alive.extend(s.alive);
        self.facing.extend(s.facing);
        self.tick.push(s.tick);
    }
}

/// Every tick of one game from its seed and actions (steps, 4) i8: a dict of (T, ...) arrays
/// in the frame layout of `bomberwm.env.views`, from the start state to the last tick, or to the
/// end of the game (`ends`). Live play sets free_for_all (Config.free_for_all).
#[pyfunction]
#[pyo3(signature = (seed, actions, free_for_all=false))]
pub fn replay<'py>(
    py: Python<'py>,
    seed: u64,
    actions: PyReadonlyArray2<'py, i8>,
    free_for_all: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let a = actions.as_slice()?;
    if actions.shape()[1] != A || a.iter().any(|&x| !(0..NUM_ACTIONS).contains(&x)) {
        return Err(PyValueError::new_err(
            "actions must be (steps, 4) int8 in [0, 6)",
        ));
    }
    let cfg = Config {
        free_for_all,
        ..Config::default()
    };
    let mut s = reset(&cfg, &mut Rng::new(seed, 0));
    let mut f = Frames::default();
    f.record(&s, &cfg);
    'game: for row in a.chunks(A) {
        let act: [i8; A] = row.try_into().unwrap();
        for t in 0..TICKS_PER_STEP {
            let ev = tick(&mut s, &act, t == 0, &cfg);
            f.record(&s, &cfg);
            if ends(&ev, &s, &cfg) {
                break 'game;
            }
        }
    }
    let (n, g) = (f.tick.len(), s.g);
    let out = PyDict::new(py);
    out.set_item("board", PyArray1::from_vec(py, f.board).reshape([n, g, g])?)?;
    out.set_item("items", PyArray1::from_vec(py, f.items).reshape([n, g, g])?)?;
    out.set_item(
        "flame_life",
        PyArray1::from_vec(py, f.flame_life).reshape([n, g, g])?,
    )?;
    out.set_item("bx", PyArray1::from_vec(py, f.bx).reshape([n, MAX_BOMBS])?)?;
    out.set_item("by", PyArray1::from_vec(py, f.by).reshape([n, MAX_BOMBS])?)?;
    out.set_item(
        "bfuse",
        PyArray1::from_vec(py, f.bfuse).reshape([n, MAX_BOMBS])?,
    )?;
    out.set_item(
        "bmask",
        PyArray1::from_vec(py, f.bmask).reshape([n, MAX_BOMBS])?,
    )?;
    out.set_item("pos", PyArray1::from_vec(py, f.pos).reshape([n, A, 2])?)?;
    out.set_item("alive", PyArray1::from_vec(py, f.alive).reshape([n, A])?)?;
    out.set_item("facing", PyArray1::from_vec(py, f.facing).reshape([n, A])?)?;
    out.set_item("tick", PyArray1::from_vec(py, f.tick))?;
    Ok(out)
}

/// The rule bots' actions (4,) i8 for the next step of the game that `seed` and `actions`
/// (steps, 4) i8 play, with that game's live bot styles (bots::live_style), and whether that
/// game is over (`ends`). For live play: the bombers that no person controls. Dead bombers and a finished
/// game get STOP. Live play sets free_for_all (Config.free_for_all).
#[pyfunction]
#[pyo3(signature = (seed, actions, free_for_all=false))]
pub fn bots<'py>(
    py: Python<'py>,
    seed: u64,
    actions: PyReadonlyArray2<'py, i8>,
    free_for_all: bool,
) -> PyResult<(Bound<'py, PyArray1<i8>>, bool)> {
    let a = actions.as_slice()?;
    if actions.shape()[1] != A || a.iter().any(|&x| !(0..NUM_ACTIONS).contains(&x)) {
        return Err(PyValueError::new_err(
            "actions must be (steps, 4) int8 in [0, 6)",
        ));
    }
    let cfg = Config {
        free_for_all,
        ..Config::default()
    };
    let mut s = reset(&cfg, &mut Rng::new(seed, 0));
    let styles: [Style; A] = {
        let mut rng = Rng::new(seed, 1);
        std::array::from_fn(|_| live_style(&mut rng))
    };
    for row in a.chunks(A) {
        let row: [i8; A] = row.try_into().unwrap();
        for t in 0..TICKS_PER_STEP {
            if ends(&tick(&mut s, &row, t == 0, &cfg), &s, &cfg) {
                return Ok((PyArray1::from_vec(py, vec![STOP; A]), true));
            }
        }
    }
    // A new stream per step: the same game state always gets the same bot actions.
    let mut rng = Rng::new(seed, 2 + (a.len() / A) as u64);
    let act = bot_actions(&s, &cfg, &styles, &mut rng).to_vec();
    Ok((PyArray1::from_vec(py, act), false))
}
