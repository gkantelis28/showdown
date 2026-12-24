// The agent's link to the search: one JSON request per line in, one reply out.
//
// Request: {role, teams (packed, any of which may be ours), lines (all battle
// messages so far), budget, worlds, memory}. Reply: {choice, turn, value, lines, mix} or {error}.
// After a battle, {remember: true, role, lines, memory} records what the opponent
// showed in the memory file and replies {remembered}.
'use strict';
const readline = require('readline');
const {Tracker, build, Teams, toID} = require('./rebuild');
const {guessTeam, recall, remember} = require('./guess');
const {search, pick} = require('./search');
const path = require('path');
const {Dex} = require(path.join(__dirname, '..', 'vendor', 'pokemon-showdown', 'dist', 'sim', 'dex'));

/** Only choices the server's own request allows: it is the authority on our side. */
function allowed(request) {
	return choice => choice.split(', ').every((part, slot) => {
		const [kind, id, ...rest] = part.split(' ');
		const active = request.active?.[slot];
		if (!active) return true;
		if (kind === 'switch') return !active.trapped;
		if (kind !== 'move') return true;
		const move = active.moves.find(m => m.id === id);
		return !!move && !move.disabled && (!rest.includes('mega') || !!active.canMegaEvo);
	});
}

/** The team the server's request describes: same names, same moves. */
function ourTeam(teams, request) {
	const fits = sets => request.side.pokemon.every(p => {
		const name = p.ident.slice(p.ident.indexOf(':') + 2);
		const set = sets.find(s => (s.name || s.species) === name);
		return set && p.moves.every(m => set.moves.some(x => toID(x) === m));
	});
	// In battle, a form left unnamed goes by its base species: Indeedee-F is Indeedee.
	const named = team => Teams.unpack(team).map(s => {
		const species = Dex.species.get(s.species || s.name);
		return toID(s.name) === species.id ? {...s, name: species.baseSpecies} : s;
	});
	return teams.map(named).find(fits);
}

async function answer({role, teams, lines, budget = 8000, worlds = 3, seed = 1, memory, remember: learn}) {
	const tracker = new Tracker();
	for (const line of lines) tracker.feed(line);
	const foe = role === 'p1' ? 'p2' : 'p1';
	if (learn) return {remembered: remember(tracker, foe, memory)};
	const past = recall(memory);
	let state = seed;
	const random = () => (state = (state * 48271) % 2147483647) / 2147483647;
	const mine = ourTeam(teams, tracker.request);
	if (!mine) return {error: 'our team is not among those given'};
	const brought = {[role]: tracker.request.side.pokemon.map(p => p.ident.slice(p.ident.indexOf(':') + 2))};

	const battles = [];
	let failure = 'no position';
	for (let i = 0; i < worlds; i++) {
		try {
			const sets = {[role]: mine, [foe]: guessTeam(tracker, foe, random, past)};
			battles.push(build(tracker, sets, brought, [seed, i, 13, 17]));
		} catch (e) {
			failure = e.message;
		}
	}
	if (!battles.length) return {error: failure};
	const result = await search(battles, role, {budget, seed, allowed: allowed(tracker.request)});
	return {choice: pick(result, random()), turn: tracker.turn, value: result.value,
		lines: result.samples, mix: result.choices.slice(0, 3)};
}

async function main() {
	for await (const line of readline.createInterface({input: process.stdin})) {
		let reply;
		try {
			reply = await answer(JSON.parse(line));
		} catch (e) {
			reply = {error: e.stack.split('\n').slice(0, 3).join(' | ')};
		}
		process.stdout.write(`${JSON.stringify(reply)}\n`);
	}
	process.exit(0);
}
main();
