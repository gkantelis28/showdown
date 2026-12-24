// Guess the opponent's sets from the team collection, given what has been seen.
'use strict';
const fs = require('fs');
const path = require('path');
const {FORMAT, Teams, toID} = require('./rebuild');
const {Dex} = require(path.join(__dirname, '..', 'vendor', 'pokemon-showdown', 'dist', 'sim', 'dex'));

const POOL = path.join(__dirname, '..', 'teams', 'pool');
const base = species => toID(Dex.species.get(species).baseSpecies);
let known = null;

/** Every set in the collection, by species, with the species it was teamed with. */
function collection() {
	if (known) return known;
	known = new Map();
	for (const row of fs.readFileSync(path.join(POOL, 'manifest.csv'), 'utf8').split(/\r?\n/)) {
		const id = row.split(',')[0];
		const file = path.join(POOL, `${id}.txt`);
		if (!row.endsWith(`,${FORMAT}`) || row.split(',')[3] !== 'yes' || !fs.existsSync(file)) continue;
		const team = Teams.import(fs.readFileSync(file, 'utf8'));
		const mates = new Set(team.map(s => base(s.species || s.name)));
		for (const set of team) {
			const key = base(set.species || set.name);
			if (!known.has(key)) known.set(key, []);
			known.get(key).push({set, mates});
		}
	}
	return known;
}

/** One plausible set, consistent with what `seen` (a tracked Pokemon) has shown. */
function guessSet(species, seen, preview, random) {
	const key = base(species);
	const moves = Object.keys(seen?.pp || {}).filter(m => m !== 'struggle');
	const item = seen?.originalItem;
	const stone = seen?.mega && Dex.items.all().find(i => Object.values(i.megaStone || {}).includes(seen.mega));
	const all = collection().get(key) || [];
	const has = (entry, move) => entry.set.moves.some(m => toID(m) === move);
	const fitsItem = e => (!item || toID(e.set.item) === item) && (!stone || toID(e.set.item) === stone.id);
	// Relax the least certain evidence first if nothing fits everything.
	let fits = all.filter(e => fitsItem(e) && moves.every(m => has(e, m)));
	if (!fits.length) fits = all.filter(fitsItem);
	if (!fits.length) fits = all;
	// Teams that share more of this preview count for more.
	const weights = fits.map(e => (1 + preview.filter(s => e.mates.has(base(s))).length) ** 3);
	let left = random() * weights.reduce((a, b) => a + b, 0);
	const found = fits.find((_, i) => (left -= weights[i]) <= 0) || fits[0];
	const set = found ? structuredClone(found.set) :
		{species, moves: ['protect'], ability: Dex.species.get(species).abilities[0], item: ''};

	// Whatever was seen is certain, even if no collected set has it.
	const extra = moves.filter(m => !set.moves.some(x => toID(x) === m));
	if (extra.length) {
		const unseen = set.moves.filter(m => !moves.includes(toID(m)));
		const kept = unseen.slice(0, Math.max(0, 4 - moves.length));
		set.moves = [...moves, ...kept].slice(0, 4);
	}
	if (stone) set.item = stone.name;
	else if (item) set.item = Dex.items.get(item).name;
	set.species ||= set.name || species;
	set.name = seen?.name || Dex.species.get(species).baseSpecies;
	return set;
}

/** Six sets for one side, from its team preview and what has been revealed. */
function guessTeam(tracker, side, random) {
	const preview = tracker.preview[side];
	const revealed = Object.values(tracker.mons[side]).filter(m => m.revealed);
	return preview.map(species => guessSet(
		species, revealed.find(m => base(m.species) === base(species)), preview, random));
}

module.exports = {guessTeam, collection};
