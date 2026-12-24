package main

// Extract observer-side messages from a Dota 2 Source 2 replay.  This is a
// diagnostic/pilot tool: it does not claim that every replay contains the
// production camera feed.  The JSONL output lets us audit whether the replay
// has enough observer information before attempting expensive rendering.

import (
	"bufio"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"strings"

	"github.com/dotabuff/manta"
	"github.com/dotabuff/manta/dota"
)

type event struct {
	Tick       uint32      `json:"tick"`
	Kind       string      `json:"kind"`
	Payload    interface{} `json:"payload,omitempty"`
	ReplayPath string      `json:"replay_path"`
}

func main() {
	path := flag.String("replay", "", "path to .dem or .dem.bz2")
	out := flag.String("out", "", "JSONL output (default stdout)")
	entityAudit := flag.Bool("entity-audit", false, "emit first observer/camera-related entity fields")
	cameraState := flag.Bool("camera-state", false, "emit changes to observer/camera entity fields")
	pauseState := flag.Bool("pause-state", false, "emit a row whenever a pause-related game-rules field changes (tick <-> game clock needs it)")
	flag.Parse()
	if *path == "" {
		flag.Usage()
		os.Exit(2)
	}

	var r io.Reader
	var close func() error
	if filepath.Ext(*path) == ".bz2" || filepath.Ext(*path) == ".zst" {
		// Valve replay mirrors in this project use a .dem.bz2 suffix, but the
		// payload is currently Zstandard (older mirrors used bzip2).  Detect the
		// magic bytes instead of trusting the filename.
		magic := make([]byte, 4)
		f, err := os.Open(*path)
		if err != nil {
			fatal(err)
		}
		_, _ = io.ReadFull(f, magic)
		_ = f.Close()
		decompressor := "bzip2"
		if len(magic) >= 4 && magic[0] == 0x28 && magic[1] == 0xb5 && magic[2] == 0x2f && magic[3] == 0xfd {
			decompressor = "zstd"
		}
		cmd := exec.Command(decompressor, "-dc", *path)
		stdout, err := cmd.StdoutPipe()
		if err != nil {
			fatal(err)
		}
		if err := cmd.Start(); err != nil {
			fatal(err)
		}
		r = stdout
		close = cmd.Wait
	} else {
		f, err := os.Open(*path)
		if err != nil {
			fatal(err)
		}
		r = f
		close = f.Close
	}
	defer func() {
		if err := close(); err != nil {
			fmt.Fprintf(os.Stderr, "close: %v\n", err)
		}
	}()

	var w io.Writer = os.Stdout
	if *out != "" {
		f, err := os.Create(*out)
		if err != nil {
			fatal(err)
		}
		defer f.Close()
		w = f
	}
	// Flush after every event so a long replay remains inspectable if parsing
	// stops unexpectedly.
	bw := bufio.NewWriter(w)
	enc := json.NewEncoder(bw)
	emit := func(kind string, payload interface{}, tick uint32) {
		if err := enc.Encode(event{Tick: tick, Kind: kind, Payload: payload, ReplayPath: *path}); err != nil {
			fatal(err)
		}
		_ = bw.Flush()
	}

	p, err := manta.NewStreamParser(r)
	if err != nil {
		fatal(err)
	}
	emit("header", map[string]interface{}{"parser": "manta", "version": "v1.5.0"}, p.Tick)

	p.Callbacks.OnCDOTAUserMsg_SpectatorPlayerClick(func(m *dota.CDOTAUserMsg_SpectatorPlayerClick) error {
		emit("spectator_player_click", map[string]interface{}{"entindex": m.GetEntindex(), "order_type": m.GetOrderType(), "target_index": m.GetTargetIndex()}, p.Tick)
		return nil
	})
	p.Callbacks.OnCDOTAUserMsg_MoveCameraToUnit(func(m *dota.CDOTAUserMsg_MoveCameraToUnit) error {
		emit("move_camera_to_unit", map[string]interface{}{"unit_ehandle": m.GetUnitEhandle()}, p.Tick)
		return nil
	})
	p.Callbacks.OnCUserMessageCameraTransition(func(m *dota.CUserMessageCameraTransition) error {
		emit("camera_transition", map[string]interface{}{"camera_type": m.GetCameraType(), "duration": m.GetDuration()}, p.Tick)
		return nil
	})
	p.Callbacks.OnCSVCMsg_SetView(func(m *dota.CSVCMsg_SetView) error {
		emit("set_view", map[string]interface{}{"entity_index": m.GetEntityIndex()}, p.Tick)
		return nil
	})
	p.Callbacks.OnCDemoFileInfo(func(m *dota.CDemoFileInfo) error {
		emit("file_info", map[string]interface{}{"playback_time": m.GetPlaybackTime(), "playback_ticks": m.GetPlaybackTicks(), "playback_frames": m.GetPlaybackFrames()}, p.Tick)
		return nil
	})
	if *entityAudit {
		seen := make(map[string]bool)
		p.OnEntity(func(e *manta.Entity, op manta.EntityOp) error {
			name := e.GetClassName()
			lname := strings.ToLower(name)
			if seen[name] || !(strings.Contains(lname, "observer") || strings.Contains(lname, "camera") || strings.Contains(lname, "spectator") || strings.Contains(lname, "player") || strings.Contains(lname, "hero")) {
				return nil
			}
			fields := make(map[string]interface{})
			for k, v := range e.Map() {
				lk := strings.ToLower(k)
				if strings.Contains(lname, "hero") {
					// Hero field names vary slightly by game build.  Keep the full
					// first snapshot so the renderer can choose the right position
					// and owner fields without guessing.
					fields[k] = v
				} else if strings.Contains(lk, "camera") || strings.Contains(lk, "view") || strings.Contains(lk, "observer") || strings.Contains(lk, "spectat") || strings.Contains(lk, "player") || strings.Contains(lk, "origin") || strings.Contains(lk, "unitname") || strings.Contains(lk, "hero") {
					fields[k] = v
				}
			}
			if len(fields) > 0 {
				seen[name] = true
				emit("entity_audit", map[string]interface{}{"class": name, "index": e.GetIndex(), "op": op.String(), "fields": fields}, p.Tick)
			}
			return nil
		})
	}
	if *pauseState {
		// Replay ticks keep running while the game is paused but the game clock
		// does not, so game_clock = (tick - horn - paused_ticks_since_horn)/30.
		lastPause := ""
		p.OnEntity(func(e *manta.Entity, op manta.EntityOp) error {
			if !strings.Contains(strings.ToLower(e.GetClassName()), "gamerulesproxy") {
				return nil
			}
			fields := map[string]interface{}{}
			for k, v := range e.Map() {
				lk := strings.ToLower(k)
				if strings.Contains(lk, "pause") || k == "m_pGameRules.m_nGameState" {
					fields[k] = v
				}
			}
			key := fmt.Sprintf("%v", fields)
			if key == lastPause {
				return nil
			}
			lastPause = key
			emit("pause_state", fields, p.Tick)
			return nil
		})
	}
	if *cameraState {
		// Game clock: one row whenever the integer game second or the game
		// state changes.  This is the authoritative join key between replay
		// ticks, the in-game clock shown on the broadcast, and VOD time.
		lastClock := ""
		p.OnEntity(func(e *manta.Entity, op manta.EntityOp) error {
			if !strings.Contains(strings.ToLower(e.GetClassName()), "gamerulesproxy") {
				return nil
			}
			m := e.Map()
			fields := map[string]interface{}{}
			for _, k := range []string{"m_pGameRules.m_fGameTime", "m_pGameRules.m_flGameStartTime", "m_pGameRules.m_flPreGameStartTime", "m_pGameRules.m_nGameState", "m_pGameRules.m_bGamePaused", "m_pGameRules.m_flStateTransitionTime"} {
				if v, ok := m[k]; ok {
					fields[k] = v
				}
			}
			if len(fields) == 0 {
				return nil
			}
			var sec int64 = -1
			if v, ok := fields["m_pGameRules.m_fGameTime"].(float32); ok {
				sec = int64(v)
			}
			key := fmt.Sprintf("%d|%v", sec, fields["m_pGameRules.m_nGameState"])
			if key == lastClock {
				return nil
			}
			lastClock = key
			emit("game_clock", fields, p.Tick)
			return nil
		})
		// Hero positions: one row per hero every heroEvery ticks (30 = 1 Hz).
		// These drive hero-follow cameras and let labels map the observer's
		// focused unit to a hero slot.
		heroEvery := uint32(30)
		lastHeroTick := make(map[int32]uint32)
		p.OnEntity(func(e *manta.Entity, op manta.EntityOp) error {
			name := e.GetClassName()
			if !strings.HasPrefix(name, "CDOTA_Unit_Hero_") {
				return nil
			}
			m := e.Map()
			// Illusions / clones share the class; keep only the original model.
			if v, ok := m["m_nIsOriginalModel"]; ok {
				switch t := v.(type) {
				case bool:
					if !t {
						return nil
					}
				case int32:
					if t == 0 {
						return nil
					}
				case uint32:
					if t == 0 {
						return nil
					}
				case uint64:
					if t == 0 {
						return nil
					}
				}
			}
			idx := e.GetIndex()
			if lt, ok := lastHeroTick[idx]; ok && p.Tick-lt < heroEvery && op&manta.EntityOpDeleted == 0 {
				return nil
			}
			lastHeroTick[idx] = p.Tick
			fields := map[string]interface{}{"class": name, "index": idx, "op": op.String()}
			for _, k := range []string{"CBodyComponent.m_cellX", "CBodyComponent.m_cellY", "CBodyComponent.m_cellZ", "CBodyComponent.m_vecX", "CBodyComponent.m_vecY", "CBodyComponent.m_vecZ", "m_iPlayerID", "m_iTeamNum", "m_lifeState", "m_iHealth", "m_iUnitNameIndex"} {
				if v, ok := m[k]; ok {
					fields[k] = v
				}
			}
			emit("hero_state", fields, p.Tick)
			return nil
		})
		last := make(map[int32]string)
		p.OnEntity(func(e *manta.Entity, op manta.EntityOp) error {
			name := strings.ToLower(e.GetClassName())
			if !strings.Contains(name, "playercontroller") && !strings.Contains(name, "playerpawn") && !strings.Contains(name, "observer") && !strings.Contains(name, "camera") {
				return nil
			}
			fields := make(map[string]interface{})
			for k, v := range e.Map() {
				lk := strings.ToLower(k)
				if strings.Contains(lk, "camera") || strings.Contains(lk, "view") || strings.Contains(lk, "spectat") || strings.Contains(lk, "broadcast") || strings.Contains(lk, "selectedhero") || strings.Contains(lk, "selectedunit") || strings.HasSuffix(lk, "playerid") {
					fields[k] = v
				}
			}
			if len(fields) == 0 {
				return nil
			}
			b, _ := json.Marshal(fields)
			key := e.GetIndex()
			if string(b) == last[key] {
				return nil
			}
			last[key] = string(b)
			if h, ok := fields["m_hSpectatorQueryUnit"].(uint64); ok && h != 16777215 {
				if target := p.FindEntityByHandle(h); target != nil {
					fields["target_entity"] = entitySummary(target)
				}
			}
			emit("camera_state", map[string]interface{}{"class": e.GetClassName(), "index": key, "op": op.String(), "fields": fields}, p.Tick)
			return nil
		})
	}
	p.Callbacks.OnCNETMsg_Tick(func(m *dota.CNETMsg_Tick) error {
		// Keep a sparse heartbeat.  It proves that the demo has a usable time
		// axis without creating a multi-million-line output.
		if p.Tick%300 == 0 {
			emit("tick", map[string]interface{}{"demo_tick": m.GetTick()}, p.Tick)
		}
		return nil
	})
	if err := p.Start(); err != nil {
		fatal(err)
	}
	emit("summary", map[string]interface{}{"last_tick": p.Tick}, p.Tick)
}

func entitySummary(e *manta.Entity) map[string]interface{} {
	result := map[string]interface{}{"class": e.GetClassName(), "index": e.GetIndex(), "serial": e.GetSerial()}
	for k, v := range e.Map() {
		lk := strings.ToLower(k)
		if strings.Contains(lk, "playerid") || strings.Contains(lk, "unitname") || strings.Contains(lk, "origin") || strings.Contains(lk, "cell") || strings.Contains(lk, "vecx") || strings.Contains(lk, "vecy") || strings.Contains(lk, "vecz") {
			result[k] = v
		}
	}
	return result
}

func fatal(err error) {
	fmt.Fprintf(os.Stderr, "dota_observer_extract: %v\n", err)
	os.Exit(1)
}
