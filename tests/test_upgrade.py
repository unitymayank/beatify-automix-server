import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import analysis

def synth_bass():
    sr = analysis.SR; t = np.arange(sr*32)/sr
    x = 0.3*np.sin(2*np.pi*440*t)  # mid tone throughout
    bass = np.where((t>=8)&(t<24), 0.8*np.sin(2*np.pi*60*t), 0.0)
    clicks = np.zeros_like(t)
    for b in np.arange(0,32,0.5): clicks[int(b*sr):int(b*sr)+200] = 0.9
    return (x+bass+clicks).astype(np.float32)

def test_fields():
    r = analysis.analyze_pcm(synth_bass(), "bass1")
    assert r["version"] == 1 and 40 <= r["bpm"] <= 220
    assert abs(r["bass_swap_in"]["time"]-8) <= 2.5, r["bass_swap_in"]
    assert abs(r["bass_swap_out"]["time"]-24) <= 2.5, r["bass_swap_out"]
    assert 0 <= r["tempo_confidence"] <= 1
    assert 0 <= r["downbeat_confidence"] <= 1
    assert -12 <= r["gain_db_to_target"] <= 12
    assert r["energy_arc"]["peak_time"] >= 0
    assert len(json.dumps(r).encode()) < 512*1024
    if r["mix_in_candidates"]:
        assert "score_breakdown" in r["mix_in_candidates"][0]
    print("ok fields", r["bpm"], r["bass_swap_in"], r["bass_swap_out"])

def test_clash():
    a = {"track_id":"a","bpm":120,"mix_out":40,"loudness":-12,
         "vocal_activity":[0.9]*30+[0.0]*20,
         "key_detail":{"camelot":"8A"},"bass_swap_out":{"time":42,"score":0.5}}
    b = {"track_id":"b","bpm":122,"mix_in":4,"loudness":-15,
         "vocal_activity":[0.9]*4+[0.0]*30,
         "key_detail":{"camelot":"9A"},"bass_swap_in":{"time":6,"score":0.4}}
    r = analysis.clash_analyses(a,b,16)
    assert r["vocal_clash_score"] == 0.0, r
    assert r["camelot_distance"] == 1 and r["harmonic_compatible"]
    assert abs(r["tempo_stretch_percent"]) < 3
    assert r["gain_adjust_b_db"] == 3.0
    assert r["overall_score"] > 0.7
    print("ok clash", r)

def test_tempo_guard():
    bpm,conf,corr = analysis.tempo_guard(240,[i*0.25 for i in range(40)],np.ones(100))
    assert bpm == 120 and corr
    bpm,conf,corr = analysis.tempo_guard(30,[i*2 for i in range(20)],np.ones(100))
    assert bpm == 60 and corr
    print("ok tempo guard")

if __name__ == "__main__":
    test_fields(); test_clash(); test_tempo_guard(); print("3/3 passed")
