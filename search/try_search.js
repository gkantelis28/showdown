// Ask the search what it would have done at turns of saved replays (as p2).
//
//   node search/try_search.js <replay folder> <battle:turn,...> <p1 team file> <p2 team file per replay...>
//
// Both real sets are given to the search, which the agent would not have live.
'use strict';
const fs = require('fs');
const path = require('path');
const {Tracker, build, Teams} = require('./rebuild');
const {search} = require('./search');

const [folder, wanted, userTeam, ...agentTeams] = process.argv.slice(2);
const load = file => Teams.import(fs.readFileSync(file, 'utf8'));
const replays = fs.readdirSync(folder).filter(f => f.endsWith('.html')).map(f => path.join(folder, f))
	.sort((a, b) => fs.statSync(a).mtimeMs - fs.statSync(b).mtimeMs);
const runs = Number(process.env.RUNS || 3);
const budget = Number(process.env.BUDGET || 10000);

/** A choice in words. */
function describe(battle, text) {
	return text.split(', ').map((part, slot) => {
		const mon = battle.p2.active[slot];
		const [kind, number, aim] = part.split(' ');
		if (kind === 'pass') return 'pass';
		if (kind === 'switch') return `${mon.name} -> ${battle.p2.pokemon[number - 1].name}`;
		const move = battle.dex.moves.get(mon.moveSlots[number - 1].id).name;
		const target = aim && aim !== 'mega' ? (aim > 0 ? battle.p1.active[aim - 1] : battle.p2.active[-aim - 1]) : null;
		return `${mon.name} ${move}${target ? ` on ${target.name}` : ''}`;
	}).join(' + ');
}

async function main() {
for (const item of wanted.split(',')) {
	const [game, turn] = item.split(':').map(Number);
	const lines = fs.readFileSync(replays[game - 1], 'utf8').split(/\r?\n/).map(l => l.trim())
		.filter(l => l.startsWith('|'));
	const sets = {p1: load(userTeam), p2: load(agentTeams[game - 1])};
	const tracker = new Tracker();
	for (const line of lines) {
		tracker.feed(line);
		if (line === `|turn|${turn}`) break;
	}
	const mine = Object.values(tracker.mons.p2).filter(m => m.revealed).map(m => m.name);
	console.log(`== battle ${game}, turn ${turn}`);
	for (let run = 1; run <= runs; run++) {
		const battle = build(tracker, sets, {p2: mine});
		const result = await search([battle], 'p2', {budget, seed: run});
		const heatran = battle.p2.active.findIndex(p => p?.species.baseSpecies === 'Heatran');
		let safe = 0;
		for (const c of result.choices) {
			const part = c.choice.split(', ')[heatran];
			const id = part.startsWith('move') ? battle.p2.active[heatran].moveSlots[part.split(' ')[1] - 1].id : 'switch';
			if (id === 'protect' || id === 'switch') safe += c.probability;
		}
		console.log(`run ${run}: score ${result.value.toFixed(2)}, ${result.samples} lines, ` +
			`Heatran protects or leaves ${(100 * safe).toFixed(0)}% of the time`);
		for (const c of result.choices.slice(0, 3)) {
			console.log(`   ${(100 * c.probability).toFixed(0)}%  ${describe(battle, c.choice)}`);
		}
	}
}
}
main();
