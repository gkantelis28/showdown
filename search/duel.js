// Play two scoring styles of the search against each other in the simulator,
// with both teams' sets known to both.
//
//   node search/duel.js <style A> <style B> <first game> <games> [ms per turn]
//
// Prints one line per game: number, A's result, then each style's Protect uses
// and move turns. Games come in pairs that swap the two teams.
'use strict';
const fs = require('fs');
const path = require('path');
const {FORMAT, Battle, Teams} = require('./rebuild');
const {search, pick, play} = require('./search');

const POOL = path.join(__dirname, '..', 'teams', 'pool');
const teams = fs.readFileSync(path.join(POOL, 'manifest.csv'), 'utf8').split(/\r?\n/)
	.filter(r => r.endsWith(`,${FORMAT}`) && r.split(',')[3] === 'yes')
	.map(r => path.join(POOL, `${r.split(',')[0]}.txt`)).filter(f => fs.existsSync(f));

async function main() {
	const [styleA, styleB, ...rest] = process.argv.slice(2);
	const [first, games, budget = 1500] = rest.map(Number);
	for (let g = first; g < first + games; g++) {
		const pair = Math.floor(g / 2);
		const a = g % 2 ? 'p1' : 'p2', b = g % 2 ? 'p2' : 'p1';
		const battle = new Battle({formatid: FORMAT, seed: [g + 1, 2, 3, 4]});
		[['p1', pair * 37 + 5], ['p2', pair * 91 + 11]].forEach(([id, n]) => battle.setPlayer(id,
			{name: id, team: Teams.pack(Teams.import(fs.readFileSync(teams[n % teams.length], 'utf8')))}));
		battle.makeChoices('default', 'default');
		const protects = {[a]: 0, [b]: 0};
		let turns = 0;
		try {
			for (; turns < 30 && !battle.ended; turns++) {
				const chosen = {};
				for (const [id, style] of [[a, styleA], [b, styleB]]) {
					const seed = g * 100 + turns + (id === a ? 1 : 51);
					const result = await search([battle], id, {budget, style, threads: 0, seed});
					chosen[id] = pick(result, ((g * 7919 + turns * 104729 + (id === a ? 0 : 331)) % 1000) / 1000);
					protects[id] += (chosen[id].match(/move (protect|detect)/g) || []).length;
				}
				if (!play(battle, a, chosen[a], chosen[b])) {
					battle.makeChoices('default', 'default');
					// The fallback does not send in replacements by itself.
					while (!battle.ended && battle.requestState === 'switch') battle.makeChoices();
				}
			}
			const result = battle.ended ? (battle.winner === a ? 'win' : battle.winner === b ? 'loss' : 'tie') : 'unfinished';
			console.log(`${g} ${result} ${protects[a]} ${protects[b]} ${turns}`);
		} catch (e) {
			console.log(`${g} error ${e.message.slice(0, 100)}`);
		}
	}
}
main();
