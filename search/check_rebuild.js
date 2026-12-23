// Check rebuild.js against the truth: play random battles in the simulator, and
// at the start of every turn rebuild the battle from one player's messages.
//
//   node search/check_rebuild.js [games] [--show N]
'use strict';
const fs = require('fs');
const path = require('path');
const {Tracker, build, FORMAT, Battle, Teams} = require('./rebuild');

const POOL = path.join(__dirname, '..', 'teams', 'pool');

function poolTeams() {
	const rows = fs.readFileSync(path.join(POOL, 'manifest.csv'), 'utf8').split(/\r?\n/);
	const header = rows[0].split(',');
	const valid = header.indexOf('valid');
	return rows.slice(1)
		.filter(r => r.endsWith(`,${FORMAT}`) && r.split(',')[valid] === 'yes')
		.map(r => path.join(POOL, `${r.split(',')[0]}.txt`))
		.filter(f => fs.existsSync(f))
		.map(f => Teams.import(fs.readFileSync(f, 'utf8')));
}

/** The messages `viewer` receives: split lines resolved to their version. */
function view(log, viewer) {
	const out = [];
	for (let i = 0; i < log.length; i++) {
		if (log[i].startsWith('|split|')) {
			out.push(log[i].endsWith(viewer) ? log[i + 1] : log[i + 2]);
			i += 2;
		} else {
			out.push(log[i]);
		}
	}
	return out;
}

/** Every joint choice the simulator would accept for one side. */
function choices(battle, id) {
	const side = battle[id];
	const req = side.activeRequest;
	if (!req || req.wait) return [''];
	const bench = side.pokemon.map((p, i) => [p, i])
		.filter(([p]) => !p.isActive && !p.fainted).map(([, i]) => `switch ${i + 1}`);
	const slots = side.active.map((mon, s) => {
		if (req.forceSwitch) return req.forceSwitch[s] ? [...bench, 'pass'] : ['pass'];
		if (!mon || mon.fainted) return ['pass'];
		const data = req.active[s];
		const out = [];
		data.moves.forEach((m, i) => {
			if (m.disabled) return;
			let targets = [''];
			if (['normal', 'any', 'adjacentFoe'].includes(m.target)) targets = [' 1', ' 2'];
			const partner = side.active[1 - s];
			if (['normal', 'any'].includes(m.target) && partner && !partner.fainted) targets.push(` -${2 - s}`);
			if (m.target === 'adjacentAlly') targets = [` -${2 - s}`];
			for (const t of targets) {
				out.push(`move ${i + 1}${t}`);
				if (data.canMegaEvo) out.push(`move ${i + 1}${t} mega`);
			}
		});
		if (!data.trapped) out.push(...bench);
		return out;
	});
	const joint = [];
	for (const a of slots[0]) {
		for (const b of slots[1]) {
			const [x, y] = [a.split(' '), b.split(' ')];
			if (x[0] === 'switch' && y[0] === 'switch' && x[1] === y[1]) continue;
			if (a.endsWith('mega') && b.endsWith('mega')) continue;
			joint.push(`${a}, ${b}`);
		}
	}
	return joint;
}

/** What should match between the real battle and the rebuilt one. */
function facts(battle, viewer) {
	const out = {};
	for (const id of ['p1', 'p2']) {
		const side = battle[id];
		for (const p of side.pokemon) {
			const k = `${id} ${p.name}`;
			out[`${k} fainted`] = p.fainted;
			if (p.fainted) continue;
			out[`${k} hp%`] = Math.floor(100 * p.hp / p.maxhp) || 1;
			if (id === viewer) out[`${k} hp`] = p.hp;
			out[`${k} status`] = p.status;
			out[`${k} item`] = p.item;
			out[`${k} species`] = p.species.name;
			out[`${k} ability`] = p.ability;
			out[`${k} active`] = p.isActive;
			if (!p.isActive) continue;
			out[`${k} slot`] = p.position;
			out[`${k} types`] = p.types.join('/');
			out[`${k} boosts`] = JSON.stringify(p.boosts);
			out[`${k} first turn`] = p.activeMoveActions === 0;
			out[`${k} speed`] = p.getStat('spe');
			out[`${k} volatiles`] = Object.keys(p.volatiles).filter(v => v !== 'gem').sort().join(' ');
			out[`${k} protect odds`] = p.volatiles.stall?.counter || 1;
			out[`${k} can mega`] = !!p.canMegaEvo;
		}
		out[`${id} side`] = Object.values(side.sideConditions)
			.map(s => `${s.id}:${s.duration || ''}`).sort().join(' ');
	}
	const f = battle.field;
	out.weather = `${f.weather}:${f.weatherState.duration || ''}`;
	out.terrain = `${f.terrain}:${f.terrainState.duration || ''}`;
	out.pseudo = Object.values(f.pseudoWeather).map(s => `${s.id}:${s.duration}`).sort().join(' ');
	const named = c => c.replace(/switch (\d+)/g, (_, n) => `switch ${battle[viewer].pokemon[n - 1].name}`);
	out['my legal choices'] = choices(battle, viewer).map(named)
		.map(c => c.split(', ').join(', ')).sort().join(';');
	return out;
}

function run(games, show) {
	const teams = poolTeams();
	let rng = 20261222;
	const rand = n => {
		rng = (rng * 48271) % 2147483647;
		return rng % n;
	};
	const wrong = {}, gaps = {};
	let turns = 0, exact = 0, shown = 0, errors = 0;
	for (let g = 0; g < games; g++) {
		const sets = {p1: teams[rand(teams.length)], p2: teams[rand(teams.length)]};
		const truth = new Battle({formatid: FORMAT, seed: [g + 1, rand(65535), rand(65535), 4]});
		for (const id of ['p1', 'p2']) truth.setPlayer(id, {name: id, team: Teams.pack(sets[id])});
		truth.makeChoices('default', 'default');
		const viewer = g % 2 ? 'p2' : 'p1';
		const tracker = new Tracker();
		let read = 0, checked = 0;
		for (let step = 0; step < 200 && !truth.ended; step++) {
			const lines = view(truth.log, viewer);
			for (; read < lines.length; read++) tracker.feed(lines[read]);
			if (truth.requestState === 'move' && truth.turn > checked && truth.turn <= 20) {
				checked = truth.turn;
				turns++;
				try {
					const brought = {p1: truth.p1.pokemon.map(p => p.name), p2: truth.p2.pokemon.map(p => p.name)};
					const copy = build(tracker, sets, brought);
					const a = facts(truth, viewer), b = facts(copy, viewer);
					const bad = Object.keys(a).filter(k => a[k] !== b[k]);
					if (!bad.length) exact++;
					for (const k of bad) {
						const kind = k.replace(/^p[12] .+? (fainted|hp%|hp|status|item|species|ability|active|slot|types|boosts|first turn|speed|volatiles|protect odds|can mega)$/, '$1')
							.replace(/^p[12] side$/, 'side');
						wrong[kind] = (wrong[kind] || 0) + 1;
						if (shown < show && (process.env.ONLY ? kind === process.env.ONLY : kind !== 'my legal choices')) {
							shown++;
							let [x, y] = [a[k], b[k]];
							if (kind === 'my legal choices') {
								const [p, q] = [new Set(x.split(';')), new Set(y.split(';'))];
								x = [...p].filter(c => !q.has(c)).slice(0, 4).join(' | ') + ` (${p.size})`;
								y = [...q].filter(c => !p.has(c)).slice(0, 4).join(' | ') + ` (${q.size})`;
							}
							console.log(`game ${g} turn ${truth.turn} ${viewer}: ${k}: real ${x} / rebuilt ${y}`);
						}
					}
				} catch (e) {
					errors++;
					if (errors <= 3) console.log(e.stack.split('\n').slice(0, 5).join('\n'));
				}
			}
			for (let tries = 0; tries < 50; tries++) {
				const picks = ['p1', 'p2'].map(id => {
					const all = choices(truth, id);
					// Switch less often than a uniform pick would.
					const moves = all.filter(c => !c.includes('switch'));
					const from = moves.length && rand(5) ? moves : all;
					return from[rand(from.length)];
				});
				if (['p1', 'p2'].every((id, i) => !picks[i] || truth[id].choose(picks[i]))) break;
				if (tries === 49) picks.forEach((_, i) => truth[['p1', 'p2'][i]].choose('default'));
				if (tries < 49) {
					truth.p1.clearChoice();
					truth.p2.clearChoice();
				}
			}
			truth.commitChoices();
		}
		for (const gap of tracker.unknown) gaps[gap] = (gaps[gap] || 0) + 1;
	}
	console.log({games, turns, exact, share: (exact / turns).toFixed(3), errors, wrong, gaps});
}

if (require.main === module) {
	const args = process.argv.slice(2);
	const at = args.indexOf('--show');
	run(Number(args[0]) || 200, at >= 0 ? Number(args[at + 1]) : 0);
}

module.exports = {view, choices, facts};
