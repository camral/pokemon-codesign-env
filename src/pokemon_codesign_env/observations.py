from collections.abc import Sequence
from dataclasses import asdict

import numpy as np
from gymnasium import spaces
from poke_env.battle import (
    Effect,
    Field,
    MoveCategory,
    PokemonGender,
    PokemonType,
    SideCondition,
    Status,
    Weather,
)
from poke_env.battle.side_condition import STACKABLE_CONDITIONS
from poke_env.data import GenData
from poke_env.data.normalize import to_id_str

from pokemon_codesign_env.configs import FormatConfig, ObservationConfig
from pokemon_codesign_env.showdown import get_parameter_values

STATS = ("hp", "atk", "def", "spa", "spd", "spe")
BOOSTS = ("accuracy", "atk", "def", "evasion", "spa", "spd", "spe")


class HumanVisibleBattleEncoder:
    """Encode configurable human-visible state as structured Gym observations."""

    def __init__(
        self,
        species: Sequence[str],
        moves: Sequence[str],
        items: Sequence[str | None],
        abilities: Sequence[str | None],
        natures: Sequence[str | None],
        observation_config: ObservationConfig | None = None,
    ):
        self.config = observation_config or ObservationConfig()
        self.species = self._vocabulary(species)
        self.moves = self._vocabulary(moves)
        self.items = self._vocabulary(items)
        self.abilities = self._vocabulary(abilities)
        self.natures = self._vocabulary(natures)
        self.statuses = self._enum_vocabulary(Status)
        self.genders = self._enum_vocabulary(PokemonGender)
        self.types = self._enum_vocabulary(PokemonType)
        self.effects = self._enum_vocabulary(Effect)
        self.fields = self._enum_vocabulary(Field)
        self.side_conditions = self._enum_vocabulary(SideCondition)
        self.weather = self._enum_vocabulary(Weather)
        self.move_categories = self._enum_vocabulary(MoveCategory)

        self.species_ids = self._ids(self.species)
        self.move_ids = self._ids(self.moves)
        self.item_ids = self._ids(self.items)
        self.ability_ids = self._ids(self.abilities)
        self.nature_ids = self._ids(self.natures)
        self.status_ids = self._ids(self.statuses)
        self.gender_ids = self._ids(self.genders)
        self.type_ids = self._ids(self.types)
        self.effect_ids = self._ids(self.effects)
        self.field_ids = self._ids(self.fields)
        self.side_condition_ids = self._ids(self.side_conditions)
        self.weather_ids = self._ids(self.weather)
        self.move_category_ids = self._ids(self.move_categories)

        self._feature_names = {"categorical": [], "continuous": [], "binary": []}
        self._categorical_highs: list[int] = []
        self._continuous_lows: list[float] = []
        self._continuous_highs: list[float] = []
        self._build_feature_schema()
        if not any(self._feature_names.values()):
            raise ValueError("ObservationConfig must enable at least one observation feature.")

        self.feature_names = tuple(
            name for names in self._feature_names.values() for name in names
        )
        self.feature_indices = {
            name: (group, idx)
            for group, names in self._feature_names.items()
            for idx, name in enumerate(names)
        }
        self.observation_space = self._build_observation_space()
        self._unknown_items: dict[int, str] = {}
        self._build_fast_index_tables()

    @classmethod
    def from_showdown(
        cls,
        format_config: FormatConfig,
        generations_allowed: tuple[int, ...] | None = None,
        types_allowed: tuple[str, ...] | None = None,
        observation_config: ObservationConfig | None = None,
    ) -> "HumanVisibleBattleEncoder":
        """Build deterministic ID tables from the configured Showdown format."""

        def values(parameter: str) -> list[str | None]:
            return get_parameter_values(
                format_config.format_id,
                parameter,
                format_config.showdown_path,
                generations_allowed=generations_allowed,
                types_allowed=types_allowed,
            )

        return cls(
            species=values("seen_species"),
            moves=values("seen_moves"),
            items=values("item"),
            abilities=values("seen_ability"),
            natures=values("nature"),
            observation_config=observation_config,
        )

    @staticmethod
    def _vocabulary(values: Sequence[str | None]) -> tuple[str, ...]:
        return tuple(sorted({to_id_str(value) for value in values if value is not None}))

    @staticmethod
    def _enum_vocabulary(enum_type) -> tuple[str, ...]:
        return tuple(sorted(member.name.lower() for member in enum_type))

    @staticmethod
    def _ids(values: Sequence[str]) -> dict[str, int]:
        return {value: idx for idx, value in enumerate(values, start=1)}

    def _categorical(self, name: str, maximum_id: int) -> None:
        self._feature_names["categorical"].append(name)
        self._categorical_highs.append(maximum_id)

    def _continuous(self, name: str, low: float = 0.0, high: float = 1.0) -> None:
        self._feature_names["continuous"].append(name)
        self._continuous_lows.append(low)
        self._continuous_highs.append(high)

    def _binary(self, name: str) -> None:
        self._feature_names["binary"].append(name)

    def _build_feature_schema(self) -> None:
        if self.config.include_turn:
            self._continuous("battle.turn")
        if self.config.include_mechanics:
            for name in (
                "force_switch",
                "trapped",
                "wait",
                "team_preview",
                "can_mega_evolve",
                "can_z_move",
                "can_dynamax",
                "can_terastallize",
            ):
                self._binary(f"battle.{name}")
        if self.config.include_weather:
            self._categorical("battle.weather_id", len(self.weather))
        if self.config.include_fields:
            for slot in range(self.config.max_fields):
                self._categorical(f"battle.field_id.{slot}", len(self.fields))
        if self.config.include_side_conditions:
            for side in ("own_side", "opponent_side"):
                for slot in range(self.config.max_side_conditions):
                    self._categorical(
                        f"battle.{side}.condition_id.{slot}",
                        len(self.side_conditions),
                    )
                    self._continuous(f"battle.{side}.condition_value.{slot}")
        if self.config.include_available_moves:
            for slot in range(self.config.move_slots):
                prefix = f"available_move.{slot}"
                self._categorical(f"{prefix}.move_id", len(self.moves))
                self._continuous(f"{prefix}.base_power")
                self._continuous(f"{prefix}.accuracy", low=0.0, high=np.inf)
                self._continuous(f"{prefix}.pp_fraction")
                self._continuous(f"{prefix}.priority", low=-1.0)
                self._categorical(f"{prefix}.category_id", len(self.move_categories))
                self._categorical(f"{prefix}.type_id", len(self.types))

        for side, included in (
            ("own_team", self.config.include_own_team),
            ("opponent_team", self.config.include_opponent_team),
        ):
            if included:
                for slot in range(self.config.team_size):
                    self._append_pokemon_schema(f"{side}.{slot}")

    def _append_pokemon_schema(self, prefix: str) -> None:
        if self.config.include_presence:
            self._binary(f"{prefix}.present")
            self._binary(f"{prefix}.revealed")
        if self.config.include_identity:
            self._continuous(f"{prefix}.level")
            self._binary(f"{prefix}.shiny")
            self._categorical(f"{prefix}.species_id", len(self.species))
            self._categorical(f"{prefix}.type_id.0", len(self.types))
            self._categorical(f"{prefix}.type_id.1", len(self.types))
            self._categorical(f"{prefix}.gender_id", len(self.genders))
        if self.config.include_health:
            self._binary(f"{prefix}.active")
            self._binary(f"{prefix}.fainted")
            self._continuous(f"{prefix}.hp_fraction", low=0.0, high=np.inf)
        if self.config.include_status:
            self._categorical(f"{prefix}.status_id", len(self.statuses))
            self._continuous(f"{prefix}.status_counter")
        if self.config.include_item:
            self._categorical(f"{prefix}.item_id", len(self.items))
        if self.config.include_ability:
            self._categorical(f"{prefix}.ability_id", len(self.abilities))
        if self.config.include_nature:
            self._categorical(f"{prefix}.nature_id", len(self.natures))
        if self.config.include_moves:
            self._categorical(f"{prefix}.last_move_id", len(self.moves))
            for slot in range(self.config.move_slots):
                self._categorical(f"{prefix}.move_id.{slot}", len(self.moves))
            for slot in range(self.config.move_slots):
                self._continuous(f"{prefix}.move_pp.{slot}")
        if self.config.include_action_state:
            self._binary(f"{prefix}.first_turn")
            self._binary(f"{prefix}.must_recharge")
            self._binary(f"{prefix}.preparing")
        if self.config.include_boosts:
            for boost in BOOSTS:
                self._continuous(f"{prefix}.boost.{boost}", low=-1.0)
        if self.config.include_stats:
            for stat in STATS:
                self._continuous(f"{prefix}.stats.{stat}")
        if self.config.include_effects:
            for slot in range(self.config.max_effects):
                self._categorical(f"{prefix}.effect_id.{slot}", len(self.effects))

    def _build_observation_space(self) -> spaces.Dict:
        observation_spaces = {}
        if self._feature_names["categorical"]:
            observation_spaces["categorical"] = spaces.MultiDiscrete(
                np.array(self._categorical_highs, dtype=np.int64) + 1,
                dtype=np.int64,
            )
        if self._feature_names["continuous"]:
            observation_spaces["continuous"] = spaces.Box(
                low=np.array(self._continuous_lows, dtype=np.float32),
                high=np.array(self._continuous_highs, dtype=np.float32),
                dtype=np.float32,
            )
        if self._feature_names["binary"]:
            observation_spaces["binary"] = spaces.MultiBinary(
                len(self._feature_names["binary"])
            )
        return spaces.Dict(observation_spaces)

    def _idx(self, name: str) -> int | None:
        entry = self.feature_indices.get(name)
        return entry[1] if entry is not None else None

    def _build_pokemon_index_slot(self, prefix: str) -> dict:
        idx = self._idx
        return {
            "present": idx(f"{prefix}.present"),
            "revealed": idx(f"{prefix}.revealed"),
            "level": idx(f"{prefix}.level"),
            "shiny": idx(f"{prefix}.shiny"),
            "species_id": idx(f"{prefix}.species_id"),
            "type_0": idx(f"{prefix}.type_id.0"),
            "type_1": idx(f"{prefix}.type_id.1"),
            "gender_id": idx(f"{prefix}.gender_id"),
            "active": idx(f"{prefix}.active"),
            "fainted": idx(f"{prefix}.fainted"),
            "hp_fraction": idx(f"{prefix}.hp_fraction"),
            "status_id": idx(f"{prefix}.status_id"),
            "status_counter": idx(f"{prefix}.status_counter"),
            "item_id": idx(f"{prefix}.item_id"),
            "ability_id": idx(f"{prefix}.ability_id"),
            "nature_id": idx(f"{prefix}.nature_id"),
            "last_move_id": idx(f"{prefix}.last_move_id"),
            "move_ids": tuple(idx(f"{prefix}.move_id.{s}") for s in range(self.config.move_slots)),
            "move_pps": tuple(idx(f"{prefix}.move_pp.{s}") for s in range(self.config.move_slots)),
            "first_turn": idx(f"{prefix}.first_turn"),
            "must_recharge": idx(f"{prefix}.must_recharge"),
            "preparing": idx(f"{prefix}.preparing"),
            "boosts": tuple((boost, idx(f"{prefix}.boost.{boost}")) for boost in BOOSTS),
            "stats": tuple((stat, idx(f"{prefix}.stats.{stat}")) for stat in STATS),
            "effects": tuple(idx(f"{prefix}.effect_id.{s}") for s in range(self.config.max_effects)),
        }

    def _build_fast_index_tables(self) -> None:
        idx = self._idx
        self._n_cat = len(self._feature_names["categorical"])
        self._n_cont = len(self._feature_names["continuous"])
        self._n_bin = len(self._feature_names["binary"])
        self._idx_turn = idx("battle.turn")
        self._idx_mechanics = (
            idx("battle.force_switch"),
            idx("battle.trapped"),
            idx("battle.wait"),
            idx("battle.team_preview"),
            idx("battle.can_mega_evolve"),
            idx("battle.can_z_move"),
            idx("battle.can_dynamax"),
            idx("battle.can_terastallize"),
        )
        self._idx_weather = idx("battle.weather_id")
        self._idx_fields = tuple(idx(f"battle.field_id.{s}") for s in range(self.config.max_fields))
        self._idx_own_side = tuple(
            (idx(f"battle.own_side.condition_id.{s}"), idx(f"battle.own_side.condition_value.{s}"))
            for s in range(self.config.max_side_conditions)
        )
        self._idx_opp_side = tuple(
            (idx(f"battle.opponent_side.condition_id.{s}"), idx(f"battle.opponent_side.condition_value.{s}"))
            for s in range(self.config.max_side_conditions)
        )
        self._idx_avail_moves = tuple(
            (
                idx(f"available_move.{s}.move_id"),
                idx(f"available_move.{s}.base_power"),
                idx(f"available_move.{s}.accuracy"),
                idx(f"available_move.{s}.pp_fraction"),
                idx(f"available_move.{s}.priority"),
                idx(f"available_move.{s}.category_id"),
                idx(f"available_move.{s}.type_id"),
            )
            for s in range(self.config.move_slots)
        )
        self._idx_own_team = (
            tuple(self._build_pokemon_index_slot(f"own_team.{s}") for s in range(self.config.team_size))
            if self.config.include_own_team
            else ()
        )
        self._idx_opp_team = (
            tuple(self._build_pokemon_index_slot(f"opponent_team.{s}") for s in range(self.config.team_size))
            if self.config.include_opponent_team
            else ()
        )

    @staticmethod
    def _normalized(value: float, scale: float) -> float:
        scaled = value / scale
        if scaled < -1.0:
            return -1.0
        if scaled > 1.0:
            return 1.0
        return float(scaled)

    @staticmethod
    def _enum_id(value, ids: dict[str, int]) -> int:
        return ids.get(value.name.lower(), 0) if value is not None else 0

    @staticmethod
    def _string_id(value: str | None, ids: dict[str, int]) -> int:
        return ids.get(to_id_str(value), 0) if value is not None else 0

    def _unknown_item(self, gen: int) -> str:
        unknown = self._unknown_items.get(gen)
        if unknown is None:
            unknown = GenData.from_gen(gen).UNKNOWN_ITEM
            self._unknown_items[gen] = unknown
        return unknown

    def _encode_available_move_fast(self, move, slot_idx, cat, cont) -> None:
        if move is None:
            return
        i_id, i_bp, i_acc, i_pp, i_pri, i_cat, i_typ = slot_idx
        cat[i_id] = self._string_id(move.id, self.move_ids)
        cont[i_bp] = self._normalized(move.base_power, 300.0)
        cont[i_acc] = float(move.accuracy)
        cont[i_pp] = self._normalized(move.current_pp, max(1, move.max_pp))
        move_entry = getattr(move, "entry", None)
        priority = move_entry.get("priority", 0) if move_entry is not None else move.priority
        cont[i_pri] = self._normalized(priority, 7.0)
        cat[i_cat] = self._enum_id(move.category, self.move_category_ids)
        cat[i_typ] = self._enum_id(move.type, self.type_ids)

    def _encode_pokemon_fast(self, pokemon, own: bool, slot: dict, cat, cont, bin_) -> None:
        if pokemon is None:
            return
        cfg = self.config
        details_visible = own or pokemon.revealed

        if cfg.include_presence:
            bin_[slot["present"]] = 1
            bin_[slot["revealed"]] = 1 if details_visible else 0
        if cfg.include_identity:
            cont[slot["level"]] = self._normalized(pokemon.level, 100.0)
            bin_[slot["shiny"]] = 1 if pokemon.shiny else 0
            cat[slot["species_id"]] = self._string_id(pokemon.species, self.species_ids)
            types = pokemon.types
            n_types = len(types)
            if n_types > 0:
                cat[slot["type_0"]] = self._enum_id(types[0], self.type_ids)
            if n_types > 1:
                cat[slot["type_1"]] = self._enum_id(types[1], self.type_ids)
            cat[slot["gender_id"]] = self._enum_id(pokemon.gender, self.gender_ids)

        if details_visible:
            if cfg.include_health:
                bin_[slot["active"]] = 1 if pokemon.active else 0
                bin_[slot["fainted"]] = 1 if pokemon.fainted else 0
                cont[slot["hp_fraction"]] = float(pokemon.current_hp_fraction)
            if cfg.include_status:
                cat[slot["status_id"]] = self._enum_id(pokemon.status, self.status_ids)
                cont[slot["status_counter"]] = self._normalized(pokemon.status_counter, 16.0)
            if cfg.include_item:
                item = pokemon.item
                if item == self._unknown_item(pokemon.gen):
                    item = None
                cat[slot["item_id"]] = self._string_id(item, self.item_ids)
            if cfg.include_ability:
                cat[slot["ability_id"]] = self._string_id(pokemon.ability, self.ability_ids)
            if cfg.include_moves:
                last_move = pokemon.last_move
                cat[slot["last_move_id"]] = self._string_id(last_move.id, self.move_ids) if last_move is not None else 0
                move_ids = slot["move_ids"]
                move_pps = slot["move_pps"]
                for m_idx, move in enumerate(pokemon.moves.values()):
                    if m_idx >= cfg.move_slots:
                        break
                    if move is not None:
                        cat[move_ids[m_idx]] = self._string_id(move.id, self.move_ids)
                        cont[move_pps[m_idx]] = self._normalized(move.current_pp, max(1, move.max_pp))
            if cfg.include_action_state:
                bin_[slot["first_turn"]] = 1 if pokemon.first_turn else 0
                bin_[slot["must_recharge"]] = 1 if pokemon.must_recharge else 0
                bin_[slot["preparing"]] = 1 if pokemon.preparing else 0
            if cfg.include_boosts:
                boosts = pokemon.boosts
                for boost, b_idx in slot["boosts"]:
                    val = boosts.get(boost, 0)
                    if val:
                        cont[b_idx] = self._normalized(val, 6.0)
            if cfg.include_effects and pokemon.effects:
                effects = sorted(self._enum_id(effect, self.effect_ids) for effect in pokemon.effects)
                eff_slots = slot["effects"]
                for e_idx, effect_id in enumerate(effects[: cfg.max_effects]):
                    cat[eff_slots[e_idx]] = effect_id

        if own:
            if cfg.include_nature:
                cat[slot["nature_id"]] = self._string_id(pokemon.nature, self.nature_ids)
            if cfg.include_stats:
                stats = pokemon.stats
                for stat, s_idx in slot["stats"]:
                    val = stats.get(stat)
                    if val:
                        cont[s_idx] = self._normalized(val, 1000.0)

    def _encode_side_conditions_fast(self, conditions: dict, side_slots, cat, cont) -> None:
        if not conditions:
            return
        ordered = sorted(conditions, key=lambda condition: condition.name)
        for slot_i, condition in enumerate(ordered[: self.config.max_side_conditions]):
            i_id, i_val = side_slots[slot_i]
            maximum = STACKABLE_CONDITIONS.get(condition)
            cat[i_id] = self._enum_id(condition, self.side_condition_ids)
            cont[i_val] = self._normalized(conditions[condition], maximum) if maximum is not None else 1.0

    def get_feature(self, observation: dict[str, np.ndarray], name: str):
        """Return one named feature from a structured observation."""
        group, index = self.feature_indices[name]
        return observation[group][index]

    def get_schema(self) -> dict:
        """Return the exact structured spaces and deterministic ID mappings."""
        return {
            "encoder": type(self).__name__,
            "observation_config": asdict(self.config),
            "feature_count": len(self.feature_names),
            "feature_names": self._feature_names,
            "categorical_nvec": [high + 1 for high in self._categorical_highs],
            "continuous_low": self._continuous_lows,
            "continuous_high": self._continuous_highs,
            "id_mappings": {
                "species": [None, *self.species],
                "moves": [None, *self.moves],
                "items": [None, *self.items],
                "abilities": [None, *self.abilities],
                "natures": [None, *self.natures],
                "statuses": [None, *self.statuses],
                "genders": [None, *self.genders],
                "types": [None, *self.types],
                "effects": [None, *self.effects],
                "fields": [None, *self.fields],
                "side_conditions": [None, *self.side_conditions],
                "weather": [None, *self.weather],
                "move_categories": [None, *self.move_categories],
            },
        }

    def encode(self, battle) -> dict[str, np.ndarray]:
        """Return configured state without simulator-private opponent information."""
        cfg = self.config
        cat = np.zeros(self._n_cat, dtype=np.int64) if self._n_cat else None
        cont = np.zeros(self._n_cont, dtype=np.float32) if self._n_cont else None
        bin_ = np.zeros(self._n_bin, dtype=np.int8) if self._n_bin else None

        if cfg.include_turn:
            cont[self._idx_turn] = self._normalized(battle.turn, 100.0)
        if cfg.include_mechanics:
            m0, m1, m2, m3, m4, m5, m6, m7 = self._idx_mechanics
            bin_[m0] = 1 if battle.force_switch else 0
            bin_[m1] = 1 if battle.trapped else 0
            bin_[m2] = 1 if battle.wait else 0
            bin_[m3] = 1 if battle.teampreview else 0
            bin_[m4] = 1 if battle.can_mega_evolve else 0
            bin_[m5] = 1 if battle.can_z_move else 0
            bin_[m6] = 1 if battle.can_dynamax else 0
            bin_[m7] = 1 if battle.can_tera else 0
        if cfg.include_weather and battle.weather:
            weather = next(iter(battle.weather), None)
            cat[self._idx_weather] = self._enum_id(weather, self.weather_ids)
        if cfg.include_fields and battle.fields:
            fields = sorted(self._enum_id(field, self.field_ids) for field in battle.fields)
            for slot_i, field_id in enumerate(fields[: cfg.max_fields]):
                cat[self._idx_fields[slot_i]] = field_id
        if cfg.include_side_conditions:
            self._encode_side_conditions_fast(battle.side_conditions, self._idx_own_side, cat, cont)
            self._encode_side_conditions_fast(battle.opponent_side_conditions, self._idx_opp_side, cat, cont)
        if cfg.include_available_moves:
            for slot_i, move in enumerate(battle.available_moves):
                if slot_i >= cfg.move_slots:
                    break
                self._encode_available_move_fast(move, self._idx_avail_moves[slot_i], cat, cont)
        if cfg.include_own_team:
            for slot_i, pokemon in enumerate(battle.team.values()):
                if slot_i >= cfg.team_size:
                    break
                self._encode_pokemon_fast(pokemon, True, self._idx_own_team[slot_i], cat, cont, bin_)
        if cfg.include_opponent_team:
            for slot_i, pokemon in enumerate(battle.opponent_team.values()):
                if slot_i >= cfg.team_size:
                    break
                self._encode_pokemon_fast(pokemon, False, self._idx_opp_team[slot_i], cat, cont, bin_)

        observation = {}
        if cat is not None:
            observation["categorical"] = cat
        if cont is not None:
            observation["continuous"] = cont
        if bin_ is not None:
            observation["binary"] = bin_
        return observation
