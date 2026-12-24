// Two-turn search over a rebuilt battle.
//
// Each side's choices are narrowed to a few (always offering protection and a
// switch), every pairing is played in the simulator, and a second turn is
// searched from each result. Both players choose at once, so each turn is solved
// as a zero-sum game and the answer is a mix of moves, not a single one.
//
// The position score counts Pokemon and HP left; it is not the trained network.
'use strict';
const path = require('path');
const {Worker, isMainThread, parentPort} = require('worker_threads');
const {Battle} = require('./rebuild');
const SIM = path.join(__dirname, '..', 'vendor', 'pokemon-showdown', 'dist', 'sim');
const {PRNG} = require(path.join(SIM, 'prng'));

const PROTECTION = new Set(['protect', 'detect', 'spikyshield', 'kingsshield', 'banefulbunker',
	'silktrap', 'burningbulwark']);
const SINGLE = ['normal', 'any', 'adjacentFoe'];
// First-turn pairings are each played with this many sets of dice.
const DICE = 3;
// The 'tempo' style. SPEED is what moving before one active foe is worth, in
// the same units as a whole Pokemon (1.0); STALL is the score given up for each
// Protect, since HP saved inside a two-turn look otherwise costs nothing.
const SPEED = 0.12;
const STALL = 0.04;

/** Load a copy of a battle, with its own dice. */
function copy(snapshot, seed) {
	const b = Battle.fromJSON(snapshot);
	b.restart(() => {});
	b.prng = new PRNG(`${seed & 0xffff},${(seed * 7 + 3) & 0xffff},${(seed * 13 + 5) & 0xffff},9`);
	return b;
}

/** Rough share of the target's HP one hit removes; only used to narrow choices. */
function estimate(battle, user, target, move) {
	if (move.category === 'Status') return 0;
	if (!battle.dex.getImmunity(move.type, target)) return 0;
	let power = move.basePower || 80;
	if (move.id === 'dragonenergy' || move.id === 'eruption' || move.id === 'waterspout') {
		power = Math.max(1, 150 * user.hp / user.maxhp);
	}
	const physical = move.category === 'Physical';
	const attack = user.getStat(physical ? 'atk' : 'spa', false, true);
	const defense = target.getStat(physical ? 'def' : 'spd', false, true);
	let damage = (22 * power * attack / defense) / 50 + 2;
	if (user.hasType(move.type)) damage *= 1.5;
	damage *= 2 ** battle.dex.getEffectiveness(move.type, target);
	return damage / target.maxhp;
}

/** The most one foe could take from a Pokemon with a single hit. */
function threat(battle, mon, foes) {
	let worst = 0;
	for (const foe of foes) {
		for (const slot of foe.moveSlots) worst = Math.max(worst, estimate(battle, foe, mon, battle.dex.moves.get(slot.id)));
	}
	return Math.min(worst, 1.5);
}

/** Scored actions for one active slot, best first. */
function slotActions(battle, id, s, width) {
	const side = battle[id];
	const req = side.activeRequest;
	const mon = side.active[s];
	const bench = side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.isActive && !p.fainted);
	if (!mon || mon.fainted || mon.volatiles.commanding) return [{text: 'pass', score: 0}];
	const foes = side.foe.active.filter(p => p && !p.fainted);
	const data = req.active[s];
	const mega = data.canMegaEvo ? ' mega' : '';
	const danger = threat(battle, mon, foes);
	const out = [];
	data.moves.forEach((m, i) => {
		if (m.disabled) return;
		const move = battle.dex.moves.get(m.id);
		// Names, not slot numbers: guessed sets can list moves in any order.
		const add = (aim, score, kind) => out.push({text: `move ${m.id}${aim}${mega}`, score, kind});
		if (PROTECTION.has(move.id)) {
			add('', 0.3 + 0.4 * Math.min(danger, 1), 'protect');
		} else if (move.category !== 'Status') {
			const fake = move.id === 'fakeout' ? (mon.activeMoveActions ? -1 : 0.5) : 0;
			if (SINGLE.includes(m.target)) {
				for (const foe of foes) {
					const hit = estimate(battle, mon, foe, move) * foe.maxhp / Math.max(1, foe.hp);
					add(` ${foe.position + 1}`, Math.min(hit, 1) + (hit >= 1 ? 0.5 : 0) + fake);
				}
			} else {
				add('', foes.reduce((t, f) => t + 0.75 * Math.min(1, estimate(battle, mon, f, move) * f.maxhp / Math.max(1, f.hp)), 0));
			}
		} else {
			// Status moves: speed control matters most when it is not already up.
			let score = 0.3;
			if (move.id === 'tailwind') score = side.sideConditions.tailwind ? 0 : 0.7;
			if (move.id === 'trickroom') score = 0.5;
			if (SINGLE.includes(m.target)) {
				for (const foe of foes) add(` ${foe.position + 1}`, score);
			} else if (m.target === 'adjacentAlly') {
				add(` -${2 - s}`, score);
			} else if (m.target === 'adjacentAllyOrSelf') {
				add(` -${s + 1}`, score);
			} else {
				add('', score);
			}
		}
	});
	if (!data.trapped) {
		for (const [p] of bench) {
			const safer = danger - threat(battle, p, foes);
			out.push({text: `switch ${p.name}`, score: 0.25 + 0.5 * safer, kind: 'switch'});
		}
	}
	out.sort((a, b) => b.score - a.score);
	const keep = out.slice(0, width);
	// Never lose sight of protecting or leaving, however they score.
	for (const kind of ['protect', 'switch']) {
		const best = out.find(a => a.kind === kind);
		if (best && !keep.includes(best)) keep.push(best);
	}
	return keep;
}

/** Up to `count` joint choices for a side, keeping protect and switch in each slot. */
function candidates(battle, id, count) {
	const side = battle[id];
	if (!side.activeRequest || side.activeRequest.wait) return [''];
	const slots = side.active.map((_, s) => slotActions(battle, id, s, 4));
	const joint = [];
	for (const a of slots[0]) {
		for (const b of slots[1]) {
			const [x, y] = [a.text.split(' '), b.text.split(' ')];
			if (x[0] === 'switch' && a.text === b.text) continue;
			if (a.text.endsWith('mega') && b.text.endsWith('mega')) continue;
			joint.push({text: `${a.text}, ${b.text}`, score: a.score + b.score, parts: [a, b]});
		}
	}
	joint.sort((a, b) => b.score - a.score);
	const keep = [];
	for (const slot of [0, 1]) {
		for (const kind of ['protect', 'switch']) {
			const best = joint.find(j => j.parts[slot].kind === kind);
			if (best && !keep.includes(best) && keep.length < count) keep.push(best);
		}
	}
	for (const j of joint) if (keep.length < count && !keep.includes(j)) keep.push(j);
	return keep.map(j => j.text);
}

/** Speed as turn order sees it, without running any ability. */
function speed(mon) {
	const boost = mon.boosts.spe;
	let value = mon.storedStats.spe * (boost > 0 ? (2 + boost) / 2 : 2 / (2 - boost));
	if (mon.side.sideConditions.tailwind) value *= 2;
	if (mon.status === 'par') value *= 0.5;
	if (mon.item === 'choicescarf') value *= 1.5;
	return value;
}

/** Active pairings where `id` moves first, less those where the foe does. */
function initiative(battle, id) {
	const alive = side => side.active.filter(p => p && !p.fainted && !p.volatiles.commanding);
	const reverse = battle.field.pseudoWeather.trickroom ? -1 : 1;
	let total = 0;
	for (const mine of alive(battle[id])) {
		for (const theirs of alive(battle[id].foe)) total += reverse * Math.sign(speed(mine) - speed(theirs));
	}
	return total;
}

/** How good a position is for `id`, from -1 (lost) to 1 (won). */
function evaluate(battle, id, style = 'plain') {
	if (battle.ended) return battle.winner === battle[id].name ? 1 : battle.winner ? -1 : 0;
	const worth = side => {
		let total = 0;
		for (const p of side.pokemon) {
			if (p.fainted) continue;
			let value = 0.4 + 0.6 * p.hp / p.maxhp;
			if (p.status === 'slp' || p.status === 'frz') value -= 0.25;
			else if (p.status) value -= 0.1;
			if (p.isActive) for (const v of Object.values(p.boosts)) value += 0.03 * v;
			total += value;
		}
		if (side.sideConditions.tailwind) total += 0.05 * side.sideConditions.tailwind.duration;
		return total;
	};
	let lead = worth(battle[id]) - worth(battle[id].foe);
	if (style === 'tempo') lead += SPEED * initiative(battle, id);
	return Math.max(-0.95, Math.min(0.95, lead / 4));
}

/** Choose both sides' actions and resolve the turn, including replacements. */
function play(battle, id, mine, theirs) {
	const foe = id === 'p1' ? 'p2' : 'p1';
	if (mine && !battle[id].choose(mine)) return false;
	if (theirs && !battle[foe].choose(theirs)) return false;
	battle.commitChoices();
	// Fainted or pivoting Pokemon: send in the healthiest of the rest.
	for (let guard = 0; battle.requestState === 'switch' && !battle.ended && guard < 6; guard++) {
		for (const side of battle.sides) {
			const need = side.activeRequest?.forceSwitch;
			if (!need) continue;
			const bench = side.pokemon.map((p, i) => [p, i]).filter(([p]) => !p.isActive && !p.fainted)
				.sort((a, b) => b[0].hp / b[0].maxhp - a[0].hp / a[0].maxhp);
			const picks = need.map(n => (n && bench.length ? `switch ${bench.shift()[1] + 1}` : 'pass'));
			if (!side.choose(picks.join(', '))) side.choose('default');
		}
		battle.commitChoices();
	}
	return true;
}

/**
 * Solve a zero-sum game (row player maximises) by regret matching. `matrices`
 * are possible worlds with the same rows: the row player does not know which
 * it is in and uses one mix; the column player does and uses one per world.
 */
function solve(matrices, rounds = 600) {
	const rows = matrices[0].length;
	const mix = r => {
		const positive = Array.from(r, v => Math.max(0, v));
		const sum = positive.reduce((a, b) => a + b, 0);
		return positive.map(v => (sum ? v / sum : 1 / r.length));
	};
	const zeros = n => new Float64Array(n);
	const regret = zeros(rows), total = zeros(rows);
	const columns = matrices.map(m => ({regret: zeros(m[0].length), total: zeros(m[0].length)}));
	for (let t = 0; t < rounds; t++) {
		const p = mix(regret);
		const qs = columns.map(c => mix(c.regret));
		const u = zeros(rows);
		matrices.forEach((m, w) => {
			for (let i = 0; i < rows; i++) {
				for (let j = 0; j < qs[w].length; j++) u[i] += m[i][j] * qs[w][j] / matrices.length;
			}
			const gain = qs[w].map((_, j) => m.reduce((s, row, i) => s + row[j] * p[i], 0));
			const value = gain.reduce((s, v, j) => s + v * qs[w][j], 0);
			for (let j = 0; j < qs[w].length; j++) {
				columns[w].regret[j] = Math.max(0, columns[w].regret[j] + value - gain[j]);
				columns[w].total[j] += qs[w][j];
			}
		});
		const value = u.reduce((s, v, i) => s + v * p[i], 0);
		for (let i = 0; i < rows; i++) {
			regret[i] = Math.max(0, regret[i] + u[i] - value);
			total[i] += p[i];
		}
	}
	const average = x => Array.from(x, v => v / rounds);
	const p = average(total);
	const qs = columns.map(c => average(c.total));
	const value = matrices.reduce((sum, m, w) => sum + m.reduce((s, row, i) =>
		s + p[i] * row.reduce((a, v, j) => a + v * qs[w][j], 0), 0), 0) / matrices.length;
	return {p, qs, value};
}

/**
 * The average score of one pairing. A Protect used again right after the last
 * one may fail; both outcomes are played and weighted by their real odds, so one
 * lucky roll never makes it look safe. null: a choice was not allowed.
 */
function resolve(snapshot, id, mine, theirs, dice, score, style = 'plain') {
	const foe = id === 'p1' ? 'p2' : 'p1';
	const first = copy(snapshot, dice);
	const stalled = choice => (choice || '').split(', ').filter(part => {
		const [kind, move] = part.split(' ');
		return kind === 'move' && first.dex.moves.get(move).stallingMove;
	}).length;
	const cost = style === 'tempo' ? STALL * (stalled(mine) - stalled(theirs)) : 0;
	const risky = [];
	for (const [side, choice] of [[id, mine], [foe, theirs]]) {
		(choice || '').split(', ').forEach((part, slot) => {
			const [kind, move] = part.split(' ');
			if (kind !== 'move') return;
			const counter = first[side].active[slot]?.volatiles.stall?.counter;
			if (counter > 1 && first.dex.moves.get(move).stallingMove) {
				risky.push({side, slot, chance: 1 / counter});
			}
		});
	}
	let total = 0;
	for (let mask = 0; mask < 2 ** risky.length; mask++) {
		const child = mask ? copy(snapshot, dice) : first;
		const forced = new Map();
		let weight = 1;
		risky.forEach(({side, slot, chance}, k) => {
			const works = !!(mask & (1 << k));
			forced.set(child[side].active[slot], works);
			weight *= works ? chance : 1 - chance;
		});
		const roll = child.randomChance;
		if (forced.size) {
			child.randomChance = function (numerator, denominator) {
				const holder = this.effect.id === 'stall' && this.effectState.target;
				return forced.has(holder) ? forced.get(holder) : roll.call(this, numerator, denominator);
			};
		}
		const allowed = play(child, id, mine, theirs);
		if (forced.size) delete child.randomChance;
		if (!allowed) return null;
		total += weight * score(child);
	}
	return total - cost;
}

/** Value of the next turn from a position: a small game of its own. */
function nextTurn(battle, id, width, seed, style) {
	if (battle.ended || battle.requestState !== 'move') return evaluate(battle, id, style);
	const foe = id === 'p1' ? 'p2' : 'p1';
	const mine = candidates(battle, id, width), theirs = candidates(battle, foe, width);
	if (!mine.length || !theirs.length) return evaluate(battle, id, style);
	const snapshot = JSON.stringify(battle.toJSON());
	const matrix = mine.map(a => theirs.map((b, j) =>
		resolve(snapshot, id, a, b, seed + j, child => evaluate(child, id, style), style) ?? -0.95));
	return solve([matrix], 200).value;
}

/** Play one pairing and score it, looking one turn further if deep. null: not allowed. */
function line({snapshot, id, mine, theirs, dice, deep, width, style}) {
	return resolve(snapshot, id, mine, theirs, dice,
		child => (deep ? nextTurn(child, id, width, dice + 11, style) : evaluate(child, id, style)), style);
}

// A line the simulator crashes on is skipped (undefined), not scored.
if (!isMainThread) {
	parentPort.on('message', job => {
		let value;
		try {
			value = line(job);
		} catch {
			value = undefined;
		}
		parentPort.postMessage(value);
	});
}

const workers = [];
/** Run jobs from `next` on count threads (or here) until it returns nothing. */
async function run(next, done, count) {
	if (!count) {
		for (let item = next(); item; item = next()) done(item, line(item.job));
		return;
	}
	while (workers.length < count) {
		const worker = new Worker(__filename);
		worker.unref();
		workers.push(worker);
	}
	await Promise.all(workers.slice(0, count).map(worker => new Promise((resolve, reject) => {
		let item = next();
		if (!item) return resolve();
		const stop = () => worker.removeAllListeners('message').removeAllListeners('error').unref();
		worker.ref();
		worker.on('error', reject);
		worker.on('message', value => {
			done(item, value);
			item = next();
			if (item) return worker.postMessage(item.job);
			stop();
			resolve();
		});
		worker.postMessage(item.job);
	})));
}

/**
 * Search from a rebuilt battle waiting for choices.
 *
 * @param battles one or more possible positions (e.g. guesses at hidden sets)
 * @param options depth 1 or 2; budget in ms; width of each turn's choices
 * @returns {choices: [{choice, probability, worst}], value, samples}
 */
async function search(battles, id,
	{depth = 2, budget = 10000, width = 9, width2 = 4, seed = 1, allowed = () => true, threads = 6, style = 'plain'} = {}) {
	const start = Date.now();
	const foe = id === 'p1' ? 'p2' : 'p1';
	const mine = candidates(battles[0], id, width).filter(allowed);
	if (!mine.length) throw new Error('no allowed choice');
	const worlds = battles.map(battle => ({
		snapshot: JSON.stringify(battle.toJSON()),
		theirs: candidates(battle, foe, width),
	}));
	for (const world of worlds) {
		world.cells = mine.map(() => world.theirs.map(() => ({shallow: 0, n: 0, base: null, deep: 0, m: 0, dead: false})));
	}
	let samples = 0;

	const item = (w, i, j, round, deep) => {
		// The same dice for every pairing in a round, so they compare fairly.
		const dice = seed * 1000 + round * 37;
		const {snapshot, theirs, cells} = worlds[w];
		return {cell: cells[i][j], deep, round, job: {snapshot, id, mine: mine[i], theirs: theirs[j], dice, deep, width: width2, style}};
	};
	const record = ({cell, deep, round}, value) => {
		if (value === undefined) return;
		if (value === null) {
			cell.dead = true;
			return;
		}
		samples++;
		if (deep) {
			cell.deep += value;
			cell.m++;
		} else {
			cell.shallow += value;
			cell.n++;
			if (round === 0) cell.base = value;
		}
	};
	// A deeper look plays the first turn with one set of dice, so it is corrected
	// by how far those dice were from the average of all of them.
	const score = c => {
		const average = c.n ? c.shallow / c.n : 0;
		return c.m ? c.deep / c.m + (average - (c.base ?? average)) / c.m : average;
	};
	// A rejected choice of ours scores as lost, one of theirs as won.
	const matrices = () => worlds.map(({cells, theirs}) => {
		const m = cells.map(row => row.map(c => (
			c.dead ? null : score(c))));
		const deadCol = theirs.map((_, j) => m.every(row => row[j] === null));
		return m.map(row => row.map((v, j) => (v !== null ? v : deadCol[j] ? 0.95 : -0.95)));
	});
	const pairings = () => worlds.flatMap(({theirs}, w) =>
		mine.flatMap((_, i) => theirs.map((_, j) => [w, i, j])));

	const first = Array.from({length: DICE}, (_, round) =>
		pairings().map(([w, i, j]) => item(w, i, j, round, false))).flat();
	await run(() => first.shift(), record, threads);
	// Then look further, likeliest pairings first, until the time is used.
	// Deeper looks start on the first dice; further shallow ones need new dice.
	let queue = [], round = depth === 2 ? 0 : DICE;
	await run(() => {
		if (Date.now() - start >= budget) return null;
		if (!queue.length) {
			const {p, qs} = solve(matrices());
			const weight = ([w, i, j]) => (p[i] + 0.05) * (qs[w][j] + 0.05);
			queue = pairings().filter(([w, i, j]) => !worlds[w].cells[i][j].dead)
				.sort((a, b) => weight(b) - weight(a))
				.map(([w, i, j]) => item(w, i, j, round, depth === 2));
			round++;
		}
		return queue.shift();
	}, record, threads);

	const values = matrices();
	const {p, value} = solve(values, 2000);
	const choices = mine.map((choice, i) => (
		{choice, probability: p[i], worst: Math.min(...values.map(m => Math.min(...m[i])))}))
		.sort((a, b) => b.probability - a.probability);
	return {choices, value, samples};
}

/** Draw one choice from the mix, ignoring slivers. */
function pick(result, random = Math.random()) {
	const usable = result.choices.filter(c => c.probability >= 0.1);
	const list = usable.length ? usable : result.choices.slice(0, 1);
	let left = random * list.reduce((s, c) => s + c.probability, 0);
	return (list.find(c => (left -= c.probability) <= 0) || list[0]).choice;
}

module.exports = {resolve, search, pick, candidates, slotActions, evaluate, play, copy};
