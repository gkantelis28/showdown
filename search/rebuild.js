// Rebuild a simulator battle from what one player has seen.
//
// Tracker reads that player's protocol messages; build() turns what it has
// tracked, plus a full set for every Pokemon on both sides, into a Battle at
// the start of the current turn. The caller supplies the sets: the agent knows
// its own, and has to guess the opponent's.
//
// Only turn-start positions are supported (not mid-turn switches). Illusion and
// Transform are not handled. How long a sleep lasts is hidden, so it is drawn
// from the game's odds. Check with `node search/check_rebuild.js`.
'use strict';
const path = require('path');
const SIM = path.join(__dirname, '..', 'vendor', 'pokemon-showdown', 'dist', 'sim');
const {Battle} = require(path.join(SIM, 'battle'));
const {Teams} = require(path.join(SIM, 'teams'));
const {Dex, toID} = require(path.join(SIM, 'dex'));

const FORMAT = 'gen9championsvgc2026regmd';
const DURATION = {
	tailwind: 4, reflect: 5, lightscreen: 5, auroraveil: 5, safeguard: 5, mist: 5,
	trickroom: 5, gravity: 5, magicroom: 5, wonderroom: 5,
	raindance: 5, sunnyday: 5, sandstorm: 5, snowscape: 5,
	electricterrain: 5, grassyterrain: 5, mistyterrain: 5, psychicterrain: 5,
	taunt: 3, encore: 3, disable: 5, yawn: 2, healblock: 2, throatchop: 2,
};
// Items that stretch a weather, terrain or screen to 8 turns.
const EXTENDERS = {
	raindance: 'damprock', sunnyday: 'heatrock', sandstorm: 'smoothrock', snowscape: 'icyrock',
	reflect: 'lightclay', lightscreen: 'lightclay', auroraveil: 'lightclay',
	electricterrain: 'terrainextender', grassyterrain: 'terrainextender',
	mistyterrain: 'terrainextender', psychicterrain: 'terrainextender',
};
const stalls = id => !!Dex.moves.get(id).stallingMove || id === 'wideguard' || id === 'quickguard';
const effectId = text => toID((text || '').replace(/^(move|ability|item): /, ''));
const tag = (args, name) => args.find(a => a.startsWith(`[${name}]`))?.slice(name.length + 2).trim();

class Tracker {
	constructor() {
		this.turn = 0;
		this.upkeeps = 0;
		this.mons = {p1: {}, p2: {}}; // by nickname
		this.active = {p1: [null, null], p2: [null, null]};
		this.sides = {p1: {}, p2: {}};
		this.field = {weather: null, terrain: null, pseudo: {}};
		this.megaUsed = {p1: false, p2: false};
		this.unknown = new Set();
		this.preview = {p1: [], p2: []};
		this.request = null;
	}

	mon(ident) {
		const side = ident.slice(0, 2);
		const name = ident.slice(ident.indexOf(':') + 2);
		return (this.mons[side][name] ||= {
			name, side, revealed: false, fainted: false, hp: null, status: '', boosts: {},
			item: undefined, ability: undefined, types: null, mega: null,
			volatiles: {}, moveActions: 0, activeTurns: 0, lastMove: null,
			pp: {}, sleptTurns: 0, protectStreak: 0, protected: false, timesHit: 0,
		});
	}

	condition(mon, text) {
		if (!text) return;
		const [hp, status] = text.split(' ');
		if (status === 'fnt' || hp === '0') {
			mon.fainted = true;
			mon.hp = [0, 100];
			mon.status = '';
			return;
		}
		const [now, max] = hp.split('/');
		mon.hp = [parseInt(now), parseInt(max)];
		mon.status = status || '';
	}

	leave(mon) {
		if (!mon) return;
		if (mon.forme && !mon.forme.permanent) mon.forme = null;
		Object.assign(mon, {
			boosts: {}, volatiles: {}, moveActions: 0, activeTurns: 0, lastMove: null,
			types: null, protectStreak: 0, protected: false, ability: undefined, preparing: null,
			lostItem: false,
		});
	}

	timed(store, id, source) {
		store[id] = {id, since: this.upkeeps, source, layers: (store[id]?.layers || 0) + 1};
	}

	feed(line) {
		if (!line.startsWith('|')) return;
		const [, kind, ...args] = line.split('|');
		const mon = /^p[12][ab]?: /.test(args[0] || '') ? this.mon(args[0]) : null;
		const from = effectId(tag(args, 'from'));
		switch (kind) {
		case 'poke':
			this.preview[args[0]].push(args[1].split(',')[0].replace('-*', ''));
			break;
		case 'request':
			if (args[0]) this.request = JSON.parse(args.join('|'));
			break;
		case 'turn':
			this.turn = parseInt(args[0]);
			break;
		case 'upkeep':
			this.upkeeps++;
			for (const slots of Object.values(this.active)) {
				for (const m of slots) {
					if (!m || m.fainted) continue;
					m.activeTurns++;
					if (!m.protected) m.protectStreak = 0;
					m.protected = false;
				}
			}
			break;
		case 'switch':
		case 'drag': {
			const side = args[0].slice(0, 2), slot = args[0][2] === 'b' ? 1 : 0;
			this.leave(this.active[side][slot]);
			this.leave(mon);
			mon.revealed = true;
			mon.species = args[1].split(',')[0];
			this.condition(mon, args[2]);
			this.active[side][slot] = mon;
			break;
		}
		case 'swap': {
			const slots = this.active[args[0].slice(0, 2)];
			slots.reverse();
			break;
		}
		case 'move': {
			const id = toID(args[1]);
			// Moves called by abilities or other moves are not the user's choice.
			if (from && from !== 'lockedmove') break;
			mon.moveActions++;
			mon.preparing = null;
			mon.lastMove = id;
			mon.pp[id] = (mon.pp[id] || 0) + 1;
			if (!stalls(id)) mon.protectStreak = 0;
			this.lastMover = mon;
			delete mon.volatiles.destinybond;
			if (id === 'minimize') mon.volatiles.minimize = {since: this.upkeeps};
			break;
		}
		case '-prepare':
			mon.preparing = toID(args[1]);
			break;
		case '-anim':
			// A charging move that fired at once (Electro Shot in rain).
			mon.preparing = null;
			break;
		case 'cant':
			mon.preparing = null;
			mon.moveActions++;
			mon.protectStreak = 0;
			if (args[1] === 'slp' || args[1] === 'frz') mon.sleptTurns++;
			if (args[1] === 'recharge') delete mon.volatiles.mustrecharge;
			break;
		case '-singleturn': {
			if (stalls(effectId(args[1])) || stalls(mon.lastMove)) {
				mon.protectStreak++;
				mon.protected = true;
			}
			break;
		}
		case '-mustrecharge':
			mon.volatiles.mustrecharge = {since: this.upkeeps};
			break;
		case '-damage':
		case '-heal':
		case '-sethp':
			this.condition(mon, args[1]);
			if (kind === '-damage' && !from) mon.timesHit++;
			break;
		case 'faint':
			mon.fainted = true;
			mon.hp = [0, 100];
			if (mon.volatiles.commanded) {
				for (const m of this.active[mon.side]) if (m) delete m.volatiles.commanding;
			}
			break;
		case '-status':
			mon.status = args[1];
			mon.sleptTurns = 0;
			break;
		case '-curestatus':
			mon.status = '';
			break;
		case '-cureteam':
			for (const m of Object.values(this.mons[mon.side])) m.status = '';
			break;
		case '-boost':
		case '-unboost': {
			const step = (kind === '-boost' ? 1 : -1) * parseInt(args[2]);
			mon.boosts[args[1]] = Math.max(-6, Math.min(6, (mon.boosts[args[1]] || 0) + step));
			break;
		}
		case '-setboost':
			mon.boosts[args[1]] = parseInt(args[2]);
			break;
		case '-clearboost':
			mon.boosts = {};
			break;
		case '-clearallboost':
			for (const slots of Object.values(this.active)) for (const m of slots) if (m) m.boosts = {};
			break;
		case '-clearnegativeboost':
			for (const [k, v] of Object.entries(mon.boosts)) if (v < 0) delete mon.boosts[k];
			break;
		case '-clearpositiveboost': {
			for (const [k, v] of Object.entries(mon.boosts)) if (v > 0) delete mon.boosts[k];
			break;
		}
		case '-invertboost':
			for (const k of Object.keys(mon.boosts)) mon.boosts[k] *= -1;
			break;
		case '-copyboost':
			mon.boosts = {...this.mon(args[1]).boosts};
			break;
		case '-swapboost': {
			const other = this.mon(args[1]);
			for (const k of (args[2] || 'atk, def, spa, spd, spe, accuracy, evasion').split(', ')) {
				[mon.boosts[k], other.boosts[k]] = [other.boosts[k] || 0, mon.boosts[k] || 0];
			}
			break;
		}
		case '-enditem':
			mon.originalItem ??= toID(args[1]);
			mon.item = '';
			mon.lostItem = true;
			break;
		case '-item':
			if (!from) mon.originalItem ??= toID(args[1]);
			mon.item = toID(args[1]);
			break;
		case '-ability':
			// Intimidate and the like announce with "boost"; Trace and Skill Swap change it.
			if (from) mon.ability = toID(args[1]);
			break;
		case '-endability':
			break;
		case 'detailschange':
		case '-formechange':
			mon.species = args[1].split(',')[0];
			mon.forme = {name: mon.species, permanent: kind === 'detailschange'};
			mon.ability = undefined;
			if (Dex.species.get(mon.species).isMega) {
				mon.mega = mon.species;
				this.megaUsed[mon.side] = true;
			}
			break;
		case '-mega':
			break;
		case '-start': {
			const id = effectId(args[1]);
			if (id === 'typechange') mon.types = args[2].split('/');
			else if (/^perish\d$/.test(id)) mon.volatiles.perishsong = {since: this.upkeeps, left: Number(id.slice(6))};
			else if (/^fallen\d$/.test(id)) mon.fallen = Number(id.slice(6));
			else if (/^stockpile\d$/.test(id)) mon.volatiles.stockpile = {since: this.upkeeps, layers: Number(id.slice(9))};
			else mon.volatiles[id] = {since: this.upkeeps, move: id === 'disable' ? toID(args[2]) : mon.lastMove};
			break;
		}
		case '-activate': {
			const id = effectId(args[1]);
			const of = tag(args, 'of');
			if (id === 'commander' && of) {
				mon.volatiles.commanding = {since: this.upkeeps};
				this.mon(of).volatiles.commanded = {since: this.upkeeps};
			} else if (of && args[1].startsWith('move: ') && Dex.moves.get(id).volatileStatus === 'partiallytrapped') {
				mon.volatiles.partiallytrapped = {since: this.upkeeps};
			}
			break;
		}
		case '-end':
			if (args.includes('[partiallytrapped]')) delete mon.volatiles.partiallytrapped;
			delete mon.volatiles[effectId(args[1])];
			break;
		case '-weather': {
			const id = toID(args[0]);
			if (id === 'none') this.field.weather = null;
			else if (!args.includes('[upkeep]')) {
				const of = tag(args, 'of');
				this.field.weather = {id, since: this.upkeeps, source: of ? this.mon(of) : null};
			}
			break;
		}
		case '-fieldstart':
		case '-fieldend': {
			const id = effectId(args[0]);
			const of = tag(args, 'of');
			const state = {id, since: this.upkeeps, source: of ? this.mon(of) : null};
			if (id.endsWith('terrain')) this.field.terrain = kind === '-fieldstart' ? state : null;
			else if (kind === '-fieldstart') this.field.pseudo[id] = state;
			else delete this.field.pseudo[id];
			break;
		}
		case '-sidestart':
		case '-sideend': {
			const side = args[0].slice(0, 2), id = effectId(args[1]);
			if (kind === '-sidestart') this.timed(this.sides[side], id, this.lastMover);
			else delete this.sides[side][id];
			break;
		}
		case '-swapsideconditions':
			this.sides = {p1: this.sides.p2, p2: this.sides.p1};
			break;
		case '-transform':
		case 'replace':
			this.unknown.add(kind);
			break;
		}
	}
}

// Volatiles rebuilt from a '-start' message; anything else is reported as a gap.
const VOLATILES = new Set([
	'confusion', 'taunt', 'encore', 'disable', 'leechseed', 'substitute', 'saltcure', 'yawn',
	'focusenergy', 'flashfire', 'attract', 'torment', 'healblock', 'throatchop', 'curse',
	'magnetrise', 'aquaring', 'ingrain', 'destinybond', 'charge', 'imprison', 'smackdown',
	'mustrecharge', 'perishsong', 'syrupbomb', 'noretreat', 'laserfocus', 'stockpile',
	'partiallytrapped', 'commanding', 'commanded', 'minimize',
]);

/**
 * @param tracker a Tracker fed with everything seen so far
 * @param sets {p1: [PokemonSet], p2: [PokemonSet]} full teams of six
 * @param brought optional {p1: [name], p2: [name]}: the four chosen, if known
 * @returns a Battle waiting for this turn's choices
 */
function build(tracker, sets, brought = {}, seed = [1, 2, 3, 4]) {
	const battle = new Battle({formatid: FORMAT, seed});
	for (const id of ['p1', 'p2']) battle.setPlayer(id, {name: id, team: Teams.pack(sets[id])});

	const picks = {};
	for (const id of ['p1', 'p2']) {
		const team = battle[id].pokemon;
		const index = name => team.findIndex(p => p.name === name);
		const order = tracker.active[id].map(m => index(m.name));
		// Seen, then known to be brought, then the rest of the team.
		const seen = Object.values(tracker.mons[id]).filter(m => m.revealed).map(m => m.name);
		for (const i of [...seen, ...(brought[id] || []), ...team.map(p => p.name)].map(index)) {
			if (order.length < 4 && i >= 0 && !order.includes(i)) order.push(i);
		}
		picks[id] = `team ${order.map(i => i + 1).join(', ')}`;
	}
	if (!battle.p1.choose(picks.p1) || !battle.p2.choose(picks.p2)) {
		throw new Error(`bad team order: ${picks.p1} / ${picks.p2}; ${tracker.active.p1.map(m => m?.name)} / ${tracker.active.p2.map(m => m?.name)}`);
	}
	battle.commitChoices();
	if (battle.requestState === 'teampreview') throw new Error(`bad team order: ${picks.p1} / ${picks.p2}`);

	const find = m => m && battle[m.side].pokemon.find(p => p.name === m.name);
	// Items as they are now, for Light Clay and weather rocks.
	for (const id of ['p1', 'p2']) {
		for (const pokemon of battle[id].pokemon) {
			const seen = tracker.mons[id][pokemon.name];
			if (seen?.mega && !pokemon.species.isMega) battle.actions.runMegaEvo(pokemon);
			else if (seen?.forme && !seen.mega && pokemon.species.name !== seen.forme.name) {
				pokemon.formeChange(seen.forme.name, null, seen.forme.permanent);
			}
		}
		if (tracker.megaUsed[id]) for (const p of battle[id].pokemon) p.canMegaEvo = false;
	}

	for (const id of ['p1', 'p2']) {
		const side = battle[id];
		let fainted = 0;
		for (const pokemon of side.pokemon) {
			const seen = tracker.mons[id][pokemon.name];
			pokemon.clearBoosts();
			pokemon.volatiles = {};
			pokemon.status = '';
			pokemon.statusState = battle.initEffectState({id: '', target: pokemon});
			pokemon.item = toID(pokemon.set.item);
			pokemon.hp = pokemon.maxhp;
			pokemon.activeMoveActions = 0;
			pokemon.activeTurns = 0;
			pokemon.lastMove = null;
			pokemon.newlySwitched = false;
			if (!seen) continue;

			if (seen.ability) {
				pokemon.ability = seen.ability;
				pokemon.abilityState = battle.initEffectState({id: seen.ability, target: pokemon});
			}
			if (seen.item !== undefined) {
				pokemon.item = seen.item;
				if (seen.lostItem && !seen.item && pokemon.ability === 'unburden' && pokemon.isActive) pokemon.addVolatile('unburden');
			}
			if (seen.fainted) {
				pokemon.hp = 0;
				pokemon.fainted = true;
				pokemon.status = 'fnt';
				fainted++;
				continue;
			}
			if (seen.hp) {
				const [now, max] = seen.hp;
				// Own HP is exact; the opponent's is a percentage, rounded down.
				pokemon.hp = max === pokemon.maxhp ? now : Math.max(1, Math.ceil(now * pokemon.maxhp / max));
			}
			if (seen.status) {
				pokemon.status = seen.status;
				const state = {id: seen.status, target: pokemon};
				if (seen.status === 'slp' || seen.status === 'frz') {
					// Sleep lasts 2 turns (1 in 3) or 3; after two failed moves it must be 3.
					// The draw uses the seed, so trying several seeds covers both.
					const short = seen.status === 'slp' && seen.sleptTurns < 2 && battle.randomChance(1, 3);
					state.startTime = short ? 2 : 3;
					state.time = Math.max(1, state.startTime - seen.sleptTurns);
				}
				if (seen.status === 'tox') state.stage = 0;
				pokemon.statusState = battle.initEffectState(state);
			}
			for (const [move, used] of Object.entries(seen.pp)) {
				const slot = pokemon.moveSlots.find(s => s.id === move);
				if (slot) slot.pp = Math.max(0, slot.maxpp - used);
			}
			pokemon.timesAttacked = seen.timesHit;
			if (seen.fallen && pokemon.ability === 'supremeoverlord') pokemon.abilityState.fallen = seen.fallen;
			if (!pokemon.isActive) continue;

			for (const [stat, value] of Object.entries(seen.boosts)) pokemon.boosts[stat] = value || 0;
			pokemon.activeMoveActions = seen.moveActions;
			pokemon.activeTurns = seen.activeTurns;
			if (seen.lastMove) pokemon.lastMove = battle.dex.getActiveMove(seen.lastMove);
			if (seen.types) {
				pokemon.setType(seen.types);
				if (pokemon.ability === 'protean') pokemon.abilityState.protean = true;
			}
			if (pokemon.ability === 'slowstart') {
				const info = seen.volatiles.slowstart;
				if (info) pokemon.abilityState.counter = Math.max(1, 5 - (tracker.upkeeps - info.since));
				else delete pokemon.abilityState.counter;
			}
			const foe = battle[id === 'p1' ? 'p2' : 'p1'].active.find(p => p && !p.fainted);
			for (const [name, info] of Object.entries(seen.volatiles)) {
				if (name === 'slowstart') continue;
				if (!VOLATILES.has(name)) {
					tracker.unknown.add(`volatile ${name}`);
					continue;
				}
				const state = {id: name, target: pokemon, source: foe, sourceSlot: foe?.getSlot()};
				if (info.move) state.move = info.move;
				if (DURATION[name]) state.duration = Math.max(1, DURATION[name] - (tracker.upkeeps - info.since));
				if (name === 'perishsong') state.duration = info.left;
				if (name === 'substitute') state.hp = Math.floor(pokemon.maxhp / 4);
				if (name === 'confusion') state.time = 2;
				if (name === 'stockpile') state.layers = info.layers;
				pokemon.volatiles[name] = battle.initEffectState(state);
			}
			if (seen.preparing) {
				pokemon.volatiles.twoturnmove = battle.initEffectState(
					{id: 'twoturnmove', target: pokemon, move: seen.preparing, duration: 1});
				pokemon.volatiles[seen.preparing] = battle.initEffectState({id: seen.preparing, target: pokemon});
			}
			if (seen.protectStreak) {
				pokemon.volatiles.stall = battle.initEffectState(
					{id: 'stall', target: pokemon, counter: Math.min(729, 3 ** seen.protectStreak), duration: 1});
			}
			if (pokemon.getItem().isChoice && seen.lastMove && pokemon.hasMove(seen.lastMove)) {
				pokemon.volatiles.choicelock = battle.initEffectState(
					{id: 'choicelock', target: pokemon, move: seen.lastMove});
			}
		}
		side.pokemonLeft = side.pokemon.length - fainted;
		side.totalFainted = fainted;

		side.sideConditions = {};
		for (const [name, info] of Object.entries(tracker.sides[id])) {
			const state = {id: name, target: side, layers: info.layers};
			const total = find(info.source)?.item === EXTENDERS[name] && EXTENDERS[name] ? 8 : DURATION[name];
			if (total) state.duration = Math.max(1, total - (tracker.upkeeps - info.since));
			side.sideConditions[name] = battle.initEffectState(state);
		}
	}

	const state = info => {
		if (!info) return battle.initEffectState({id: ''});
		const source = find(info.source) || undefined;
		let total = DURATION[info.id];
		if (total && source && source.item === EXTENDERS[info.id]) total = 8;
		const out = {id: info.id, source, sourceSlot: source?.getSlot()};
		if (total) out.duration = Math.max(1, total - (tracker.upkeeps - info.since));
		return battle.initEffectState(out);
	};
	battle.field.weather = tracker.field.weather?.id || '';
	battle.field.weatherState = state(tracker.field.weather);
	battle.field.terrain = tracker.field.terrain?.id || '';
	battle.field.terrainState = state(tracker.field.terrain);
	battle.field.pseudoWeather = {};
	for (const [name, info] of Object.entries(tracker.field.pseudo)) battle.field.pseudoWeather[name] = state(info);

	battle.turn = tracker.turn;
	for (const id of ['p1', 'p2']) for (const p of battle[id].active) if (p) p.trapped = p.maybeTrapped = false;
	for (const p of battle.getAllActive()) {
		p.moveThisTurn = '';
		battle.runEvent('DisableMove', p);
		for (const slot of p.moveSlots) {
			const move = battle.dex.getActiveMove(slot.id);
			battle.singleEvent('DisableMove', move, null, p);
		}
		for (const slot of p.moveSlots) if (slot.disabled === 'hidden') slot.disabled = false;
	}
	battle.makeRequest('move');
	return battle;
}

module.exports = {Tracker, build, FORMAT, Battle, Teams, toID};
