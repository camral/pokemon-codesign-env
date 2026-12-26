/**
 * Play or re-run battles in the real Pokemon Showdown simulator, in process (no server).
 *
 * Reads one JSON record per line on stdin and writes one JSON result per line on stdout.
 *   record: {format, seed: "a,b,c,d", teams: [packed, packed], choices?: [{p1?, p2?}, ...], policySeed?, maxDecisions?, withRequests?}
 *   result: the record with the choices made, plus {log, told, draws, states, winner, turns, ended} or {error}
 * With `choices` the battle is re-run; without, both sides pick random legal choices from `policySeed`.
 * With Team Preview both sides put their teams in the order of `orders` ("312"), or a random one. That is no decision: `preview` holds what was
 * told and asked before it, all else begins after it.
 * `draws` lists every number the battle took from its generator, to find the first one where two engines part.
 * `told` splits the log by choice: the lines before the first one, then those after each, as they stood when the players got them.
 * `requests` (only if asked for) holds what each side was asked then, as JSON text, null once the battle is over.
 * `refused` lists for each decision the choices that Showdown refused before those made, with the new request it sent.
 * `states` holds the battle before each decision and at the end (see `snapshot`); Pokemon keep their team-sheet order.
 *
 *   node tools/parity/reference.js pokemon-showdown < records.jsonl > results.jsonl
 */
'use strict';
const path = require('path');
const readline = require('readline');

const showdown = path.resolve(process.argv[2] || 'pokemon-showdown');
const { Battle } = require(path.join(showdown, 'dist/sim/battle'));
const { PRNG } = require(path.join(showdown, 'dist/sim/prng'));
const { Teams } = require(path.join(showdown, 'dist/sim/teams'));

function options(request, gen) {
	const bench = request.side.pokemon.map((mon, i) => [mon, i + 1])
		.filter(([mon]) => !mon.active && !mon.condition.endsWith(' fnt')).map(([, slot]) => `switch ${slot}`);
	if (request.forceSwitch && request.side.pokemon.some(mon => mon.reviving)) {
		return request.side.pokemon.map((mon, i) => [mon, i + 1]).filter(([mon]) => mon.condition.endsWith(' fnt')).map(([, slot]) => `switch ${slot}`);
	}
	if (request.forceSwitch) return bench.length ? bench : ['pass'];
	const active = request.active[0];
	const moves = active.moves.map((move, i) => [move, i + 1])
		.filter(([move]) => !move.disabled).map(([, slot]) => `move ${slot}`);
	if (active.canMegaEvo) moves.push(...moves.map(move => `${move} mega`));
	else if (active.canZMove && gen === 7) moves.push(...active.canZMove.flatMap((z, i) => z ? [`move ${i + 1} zmove`] : []));
	else if (active.canDynamax) moves.push(...active.maxMoves.maxMoves.flatMap((move, i) => move.disabled ? [] : [`move ${i + 1} dynamax`]));
	else if (active.canTerastallize) moves.push(...moves.map(move => `${move} terastallize`));
	return active.trapped ? moves : moves.concat(bench);
}

/** Make one random legal choice. A choice can be refused (a hidden trapping ability), so try the options in random order. */
function chooseRandomly(battle, side, policy, refused) {
	const candidates = options(side.activeRequest, side.battle.gen);
	policy.shuffle(candidates);
	for (const choice of candidates) {
		if (battle.choose(side.id, choice)) return choice;
		refused.push({ side: side.id, choice, request: JSON.stringify(side.activeRequest) });
	}
	throw new Error(`${side.id} has no accepted choice among ${candidates.join(', ')}: ${side.choice.error}`);
}

const VOLATILE_BOOSTS = ['atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion'];

// The number that each condition keeps besides its duration
const VALUES = {
	confusion: state => state.time, stall: state => state.counter, substitute: state => Math.round(state.hp * 100),
 lockedmove: state => state.trueDuration || 0, stockpile: state => state.layers, gmaxchistrike: state => state.layers,
	furycutter: state => state.multiplier, rollout: state => state.hitCount, iceball: state => state.hitCount, metronome: state => state.numConsecutive,
 bide: state => state.totalDamage ?? state.damage, residualdmg: state => state.counter,
	spikes: state => state.layers, toxicspikes: state => state.layers, encore: state => state.move, disable: state => state.move,
 choicelock: state => state.move, twoturnmove: state => state.move,
};

function conditions(states) {
	return Object.fromEntries(Object.entries(states).filter(([, state]) => state).map(([id, state]) => [id, [state.duration || 0, VALUES[id] ? VALUES[id](state) : 0]]));
}

/** The options the simulator accepts, hidden ones refused: move slots 0-3, party positions 4-9, moves with Mega Evolution 10-13, as Z-Moves 14-17, with Dynamax 18-21 or Terastallization 22-25. A locked or Struggling Pokemon has option 0. */
function legal(side) {
	const request = side.activeRequest, active = side.active[0];
	if (!request || request.wait) return [];
	if (request.forceSwitch && side.slotConditions[0].revivalblessing) return side.pokemon.map((mon, i) => [mon, i + 4]).filter(([mon]) => mon.fainted).map(([, i]) => i);
	const bench = side.pokemon.map((mon, i) => [mon, i + 4]).filter(([mon, i]) => i > 4 && !mon.fainted && mon.hp).map(([, i]) => i);
	if (request.forceSwitch) return bench;
	if (side.battle.gen === 1) { // a move that cannot be chosen is not hidden here, but "Fight" can stand for all of them
		return [...request.active[0].moves.map((move, i) => [move, i]).filter(([move]) => !move.disabled).map(([, i]) => i), ...active.trapped ? [] : bench];
	}
	const moves = active.getLockedMove() || active.getSemiLockedMove() ? [] : active.getMoves().map((move, i) => [move, i]).filter(([move]) => !move.disabled).map(([, i]) => i);
	const usable = moves.length ? moves : [0];
	const way = active.getLockedMove() || !moves.length ? 0 : active.canMegaEvo ? 10 : active.canTerastallize ? 22 : 0;
	const crystals = side.battle.gen !== 7 || way || active.getLockedMove() || !moves.length ? null : side.battle.actions.canZMove(active);
	const grows = way || active.getLockedMove() || !moves.length ? null : active.getDynamaxRequest();
	return [...usable, ...(grows ? grows.maxMoves : []).flatMap((move, i) => move.disabled ? [] : [i + 18]), ...way ? usable.map(i => i + way) : [], ...(crystals || []).flatMap((z, i) => z ? [i + 14] : []), ...active.trapped ? [] : bench];
}

function snapshot(battle, rosters) {
	return {
		seed: battle.prng.getSeed(), turn: battle.turn, ended: battle.ended, lastDamage: battle.gen === 1 ? battle.lastDamage : 0,
		field: { ...conditions(battle.field.pseudoWeather), ...(battle.field.weather && { [battle.field.weather]: [battle.field.weatherState.duration || 0, 0] }),
			...(battle.field.terrain && { [battle.field.terrain]: [battle.field.terrainState.duration || 0, 0] }) },
		sides: battle.sides.map((side, s) => {
			const active = side.active[0];
			const request = side.activeRequest;
			return {
				request: !request || request.wait ? 'wait' : request.forceSwitch ? 'switch' : 'move',
				active: rosters[s].indexOf(active),
				order: side.pokemon.map(mon => rosters[s].indexOf(mon)),
				boosts: VOLATILE_BOOSTS.map(stat => active.boosts[stat]),
				conditions: { ...conditions(battle.gen > 2 || !active.volatiles.mist ? active.volatiles : { ...active.volatiles, mist: undefined, whitemist: active.volatiles.mist }), ...conditions(side.sideConditions), ...conditions(side.slotConditions[0]) },
				ability: active.ability, species: active.species.id, types: active.types, added: active.addedType || '', stats: Object.values(active.storedStats), modified: battle.gen === 1 ? Object.values(active.modifiedStats) : [], speed: active.speed,
				moves: active.moveSlots.map(slot => slot.id), lastMove: active.lastMove ? active.lastMove.isMax && active.lastMove.baseMove || active.lastMove.id : '', lastItem: active.lastItem, legal: legal(side),
				mons: rosters[s].map(mon => ({
					hp: mon.hp, maxhp: mon.maxhp, item: mon.item, status: mon.fainted ? '' : mon.status,
					statusTime: mon.status === 'slp' ? mon.statusState.time : mon.status === 'tox' ? mon.statusState.stage || 0 : 0,
					pp: mon.moveSlots.map(slot => slot.pp),
				})),
			};
		}),
	};
}

function play(record) {
	const battle = new Battle({ formatid: record.format, seed: record.seed });
	const draws = [];
	const next = battle.prng.rng.next.bind(battle.prng.rng);
	battle.prng.rng.next = () => {
		const value = next();
		draws.push(value);
		return value;
	};
	record.teams.forEach((team, i) => battle.setPlayer(`p${i + 1}`, { name: `Player ${i + 1}`, team: Teams.unpack(team) }));

	const rosters = battle.sides.map(side => side.pokemon.slice());
	const policy = new PRNG(record.policySeed || '1,2,3,4');
	const asked = () => battle.sides.map(side => (battle.ended || !side.activeRequest ? null : JSON.stringify(side.activeRequest)));
	let preview, orders;
	if (battle.requestState === 'teampreview') {
		preview = { told: battle.log.slice(), requests: asked() };
		orders = record.orders || battle.sides.map(side => { const order = side.pokemon.map((mon, i) => i + 1); policy.shuffle(order); return order.join(''); });
		battle.sides.forEach((side, s) => { if (!battle.choose(side.id, `team ${orders[s]}`)) throw new Error(side.choice.error); });
	}
	const states = [snapshot(battle, rosters)];
	const told = [battle.log.slice(preview ? preview.told.length : 0)];
	const requests = record.withRequests ? [asked()] : undefined;
	let sent = battle.log.length;
	const choices = [], refused = [];
	const limit = record.choices ? record.choices.length : record.maxDecisions || 2000;
	while (!battle.ended && choices.length < limit) {
		// Read who must act before anyone does: the last choice advances the battle and replaces the requests.
		const waiting = battle.sides.filter(side => side.activeRequest && !side.activeRequest.wait);
		const made = {}, refusals = [];
		for (const side of waiting) {
			if (!record.choices) {
				made[side.id] = chooseRandomly(battle, side, policy, refusals);
				continue;
			}
			const choice = record.choices[choices.length][side.id];
			if (!choice || !battle.choose(side.id, choice)) {
				throw new Error(`decision ${choices.length}: ${side.id} cannot choose ${choice}: ${side.choice.error}`);
			}
			made[side.id] = choice;
		}
		choices.push(made);
		refused.push(refusals);
		states.push(snapshot(battle, rosters));
		told.push(battle.log.slice(sent));
		if (requests) requests.push(asked());
		sent = battle.log.length;
	}
	const result = { ...record, orders, preview, choices, log: battle.log, told, requests, refused, draws, states, winner: battle.winner || null, turns: battle.turn, ended: battle.ended };
	battle.destroy();
	return result;
}

readline.createInterface({ input: process.stdin }).on('line', line => {
	if (!line.trim()) return;
	const record = JSON.parse(line);
	let result;
	try {
		result = play(record);
	} catch (error) {
		result = { ...record, error: String(error.stack || error) };
	}
	process.stdout.write(JSON.stringify(result) + '\n');
});
