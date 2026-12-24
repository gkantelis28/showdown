// Guess the opponent's sets from the team collection, given what has been seen
// in this battle and what past opponents showed (the memory file).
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

/** What a tracked Pokemon has shown for certain: its moves and item. */
function shown(seen) {
	const stone = seen?.mega && Dex.items.all().find(i => Object.values(i.megaStone || {}).includes(seen.mega));
	return {
		moves: Object.keys(seen?.pp || {}).filter(m => m !== 'struggle'),
		item: stone ? stone.id : seen?.originalItem || '',
	};
}

const has = (set, move) => set.moves.some(m => toID(m) === move);
const agrees = (set, facts) => (!facts.item || toID(set.item) === facts.item) && facts.moves.every(m => has(set, m));

/** `set` changed as little as needed to match what was shown. */
function fit(set, {moves, item}) {
	const changed = structuredClone(set);
	if (moves.some(m => !has(changed, m))) {
		const unseen = changed.moves.filter(m => !moves.includes(toID(m)));
		changed.moves = [...moves, ...unseen.slice(0, Math.max(0, 4 - moves.length))].slice(0, 4);
	}
	if (item) changed.item = Dex.items.get(item).name;
	return changed;
}

/** One plausible set, consistent with what `seen` (a tracked Pokemon) has shown. */
function guessSet(species, seen, preview, random, past) {
	const facts = shown(seen);
	const blank = {species, moves: ['protect'], ability: Dex.species.get(species).abilities[0], item: ''};
	const all = [...(collection().get(base(species)) || [])];
	// A past opponent's set that the collection lacks becomes one of its own.
	for (const old of past) {
		if (all.some(e => agrees(e.set, old))) continue;
		const near = all.find(e => old.item && toID(e.set.item) === old.item) || all[0];
		all.push({set: fit(near?.set || blank, old), mates: new Set(old.mates)});
	}
	// Relax the least certain evidence first if nothing fits everything.
	let fits = all.filter(e => agrees(e.set, facts));
	if (!fits.length) fits = all.filter(e => agrees(e.set, {moves: [], item: facts.item}));
	if (!fits.length) fits = all;
	// Teams that share more of this preview count for more, and so do sets that
	// past opponents were seen using.
	const weights = fits.map(e => (1 + preview.filter(s => e.mates.has(base(s))).length) ** 3 *
		(1 + past.filter(old => agrees(e.set, old)).length));
	let left = random() * weights.reduce((a, b) => a + b, 0);
	const found = fits.find((_, i) => (left -= weights[i]) <= 0) || fits[0];
	// Whatever was seen is certain, even if no set has it.
	const set = fit(found ? found.set : blank, facts);
	set.species ||= set.name || species;
	set.name = seen?.name || Dex.species.get(species).baseSpecies;
	return set;
}

/** Past opponents' Pokemon, one JSON object per line. */
function recall(file) {
	if (!file || !fs.existsSync(file)) return [];
	return fs.readFileSync(file, 'utf8').split('\n').filter(Boolean).map(line => JSON.parse(line));
}

/** Add to the memory file whatever one side showed in a battle. */
function remember(tracker, side, file) {
	const mates = tracker.preview[side].map(base);
	// Zoroark's disguise puts its moves on a teammate, so learn nothing from its team.
	if (mates.includes('zoroark')) return 0;
	const records = Object.values(tracker.mons[side]).filter(m => m.revealed)
		.map(m => ({species: base(m.species), ...shown(m), mates}))
		// Anything after Transform was copied, not its own.
		.map(r => (r.moves.includes('transform') ? {...r, moves: ['transform']} : r))
		.filter(r => r.moves.length || r.item);
	fs.mkdirSync(path.dirname(file), {recursive: true});
	fs.appendFileSync(file, records.map(r => `${JSON.stringify(r)}\n`).join(''));
	return records.length;
}

/** Six sets for one side, from its team preview and what has been revealed. */
function guessTeam(tracker, side, random, memory = []) {
	const preview = tracker.preview[side];
	const revealed = Object.values(tracker.mons[side]).filter(m => m.revealed);
	return preview.map(species => guessSet(
		species, revealed.find(m => base(m.species) === base(species)), preview, random,
		memory.filter(r => r.species === base(species))));
}

module.exports = {guessTeam, collection, recall, remember};
