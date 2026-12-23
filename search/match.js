// Play the search against a bot that always takes its biggest hit, in the
// simulator, with both teams' sets known to the search.
//
//   node search/match.js <depth> <first game> <games> [ms per turn]
'use strict';
const fs = require('fs');
const path = require('path');
const {FORMAT, Battle, Teams} = require('./rebuild');
const {search, pick, play, slotActions} = require('./search');

const POOL = path.join(__dirname, '..', 'teams', 'pool');
const teams = fs.readFileSync(path.join(POOL, 'manifest.csv'), 'utf8').split(/\r?\n/)
	.filter(r => r.endsWith(`,${FORMAT}`) && r.split(',')[3] === 'yes')
	.map(r => path.join(POOL, `${r.split(',')[0]}.txt`)).filter(f => fs.existsSync(f));

function greedy(battle, id) {
	return battle[id].active.map((_, s) => {
		const all = slotActions(battle, id, s, 99);
		return (all.find(a => a.kind !== 'protect' && a.kind !== 'switch') || all[0]).text;
	}).join(', ');
}

async function main() {
	const [depth, first, games, budget = 3000] = process.argv.slice(2).map(Number);
	for (let g = first; g < first + games; g++) {
		// Two games per pair of teams, sides swapped, so team strength cancels.
		const pair = Math.floor(g / 2);
		const ours = g % 2 ? 'p1' : 'p2';
		const battle = new Battle({formatid: FORMAT, seed: [g + 1, 2, 3, 4]});
		[['p1', pair * 37 + 5], ['p2', pair * 91 + 11]].forEach(([id, n]) => battle.setPlayer(id,
			{name: id, team: Teams.pack(Teams.import(fs.readFileSync(teams[n % teams.length], 'utf8')))}));
		battle.makeChoices('default', 'default');
		for (let turn = 0; turn < 30 && !battle.ended; turn++) {
			const result = await search([battle], ours, {depth, budget, threads: 0, seed: g * 100 + turn + 1});
			const theirs = greedy(battle, ours === 'p1' ? 'p2' : 'p1');
			const mine = pick(result, ((g * 7919 + turn * 104729) % 1000) / 1000);
			if (!play(battle, ours, mine, theirs)) play(battle, ours, 'default', 'default');
		}
		console.log(`${g} ${battle.ended ? (battle.winner === ours ? 'win' : 'loss') : 'unfinished'}`);
	}
}
main();
