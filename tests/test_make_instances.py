from collections import Counter

from campaign import make_instances as mi


def test_settings_follow_the_protocol():
    groups = Counter(group for group, *_ in mi.settings())
    assert groups == {"q1a": 33, "q1b": 18, "q3c": 10}
    q3c = {(n, m, p) for group, _, n, m, p in mi.settings() if group == "q3c"}
    assert (500, 1000, 0.02) in q3c
    assert (2000, 4000, 0.005) in q3c


def test_rows_have_unique_seeds_and_ten_instances_per_setting():
    rows = mi.generated_rows()
    assert Counter(r["group"] for r in rows) == mi.EXPECTED
    assert len({r["seed"] for r in rows}) == len(rows)
    per_setting = Counter((r["group"], r["n"], r["m"], r["p"]) for r in rows)
    assert set(per_setting.values()) == {mi.PER_SETTING}


def test_settings_shared_by_q1a_and_q1b_have_one_block():
    blocks = {}
    for row in mi.generated_rows():
        if row["group"] in ("q1a", "q1b"):
            blocks.setdefault((row["n"], row["m"], row["p"]), set()).add(row["block"])
    assert all(len(b) == 1 for b in blocks.values())
    assert blocks[(10, 20, 0.2)] == {"q1_n10_r2_p0.2"}


def test_committed_instances_match_a_new_generation():
    mi.check()


def test_check_leaves_the_additional_instances_of_q4_to_their_script(tmp_path):
    header = "instance,file,family,group,block,n,m,p,seed,density\n"
    own = "rand_a,data/a.txt,generated,q1a,q1_n10_r2_p0.1,10,20,0.1,100001,0.1\n"
    extra = "rand_x,data/x.txt,generated,q4-extra,q4_b01,70,70,0.1,400001,0.1\n"
    path = tmp_path / "manifest.csv"
    path.write_text(header + own + extra)
    assert mi.own_manifest_text(path) == header + own
