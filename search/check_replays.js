// Check rebuild.js on saved replays: rebuild each turn from the replay, play the
// moves that were made, and see whether the same Pokemon faint.
//
//   node search/check_replays.js <replay folder> <p1 team file> <p2 team file per replay...>
//
// Damage rolls differ, so a turn counts as reproduced if any of 40 seeds gives
// exactly the real knockouts. Pokemon that never acted (flinched, asleep or
// knocked out first) have no recorded choice and are given an ordinary attack.
'use strict';
const fs = require('fs');
const path = require('path');
const {Tracker, build, Teams, toID} = require('./rebuild');

const [folder, userTeam, ...agentTeams] = process.argv.slice(2);
const load = file => Teams.import(fs.readFileSync(file, 'utf8'));
const replays = fs.readdirSync(folder).filter(f => f.endsWith('.html')).map(f => path.join(folder, f))
	.sort((a, b) => fs.statSync(a).mtimeMs - fs.statSync(b).mtimeMs);

const nameOf = ident => ident.slice(ident.indexOf(':') + 2);
const faints = lines => lines.filter(l => l.startsWith('|faint|'))
	.map(l => `${l.split('|')[2].slice(0, 2)} ${nameOf(l.split('|')[2])}`).sort().join(', ');

/** One side's recorded choices for a turn, in the simulator's syntax. */
function choice(battle, id, lines) {
	const side = battle[id];
	const slots = side.active.map((pokemon, slot) => {
		if (!pokemon || pokemon.fainted) return 'pass';
		const me = `${id}${'ab'[slot]}: ${pokemon.name}`;
		const mega = lines.some(l => l.startsWith(`|-mega|${me}|`)) ? ' mega' : '';
		for (const line of lines) {
			const [, kind, ident, detail, target] = line.split('|');
			// A switch before this Pokemon acted replaces it (not a mid-turn pivot).
			if (kind === 'switch' && ident.startsWith(`${id}${'ab'[slot]}:`)) {
				const to = side.pokemon.findIndex(p => p.name === nameOf(ident));
				return `switch ${to + 1}`;
			}
			if (kind !== 'move' || ident !== me) continue;
			const index = pokemon.moveSlots.findIndex(m => m.id === toID(detail));
			const type = battle.dex.moves.get(detail).target;
			let aim = '';
			if (['normal', 'any', 'adjacentFoe'].includes(type)) {
				const t = /^(p[12])([ab])/.exec(target || '');
				const at = t ? 'ab'.indexOf(t[2]) + 1 : 1;
				aim = t && t[1] === id ? ` -${at}` : ` ${at}`;
			}
			return `move ${index + 1}${aim}${mega}`;
		}
		return null;
	});
	return slots.map((c, slot) => {
		if (c) return c;
		const data = side.activeRequest.active[slot];
		// A priority move such as Protect would have shown up, so pick an ordinary attack.
		const unseen = data.moves.findIndex(m => {
			const move = battle.dex.moves.get(m.id);
			return !m.disabled && move.category !== 'Status' && move.priority <= 0;
		});
		const i = unseen >= 0 ? unseen : data.moves.findIndex(m => !m.disabled);
		return `move ${i + 1}${['normal', 'any', 'adjacentFoe'].includes(data.moves[i].target) ? ' 1' : ''}`;
	}).join(', ');
}

let turns = 0, same = 0, failed = 0;
replays.forEach((file, game) => {
	const lines = fs.readFileSync(file, 'utf8').split(/\r?\n/).map(l => l.trim()).filter(l => l.startsWith('|'));
	const sets = {p1: load(userTeam), p2: load(agentTeams[game])};
	const whole = new Tracker();
	lines.forEach(l => whole.feed(l));
	const brought = Object.fromEntries(['p1', 'p2'].map(
		id => [id, Object.values(whole.mons[id]).filter(m => m.revealed).map(m => m.name)]));
	const starts = lines.map((l, i) => l.startsWith('|turn|') ? i : -1).filter(i => i >= 0);
	const tracker = new Tracker();
	let read = 0;
	starts.forEach((start, n) => {
		for (; read <= start; read++) tracker.feed(lines[read]);
		const rest = lines.slice(start + 1, starts[n + 1] ?? lines.length);
		// Only the turn itself: replacements after it are a separate choice.
		const end = rest.indexOf('|upkeep');
		const turn = end >= 0 ? rest.slice(0, end) : rest;
		turns++;
		let hits = 0, error = '';
		for (let seed = 0; seed < 40; seed++) {
			const battle = build(tracker, sets, brought, [seed, 11, 13, 17]);
			const from = battle.log.length;
			const [a, b] = ['p1', 'p2'].map(id => choice(battle, id, turn));
			if (!battle.p1.choose(a) || !battle.p2.choose(b)) {
				error = `illegal: ${a} / ${b}: ${battle.p1.choice.error} ${battle.p2.choice.error}`;
				break;
			}
			battle.commitChoices();
			if (faints(battle.log.slice(from)) === faints(turn)) hits++;
			// SHOW=4:1 prints what the simulator did in battle 4, turn 1.
			if (seed === 0 && process.env.SHOW?.split(',').includes(`${game + 1}:${tracker.turn}`)) {
				const notable = /^\|(move|faint|-damage|switch|-fail|-miss|-immune|-enditem|cant|-activate)/;
				console.log(`== ${game + 1}:${tracker.turn} chose ${a} / ${b}`);
				console.log(battle.log.slice(from).filter(l => notable.test(l) && !l.includes('/100')).join('\n'));
			}
		}
		if (error) failed++;
		if (hits) same++;
		else console.log(`battle ${game + 1} turn ${tracker.turn}: ${error || `real knockouts "${faints(turn)}" never reproduced`}`);
	});
});
console.log({turns, reproduced: same, illegal: failed});
