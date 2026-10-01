import pytest
from showdown_vgc_agent.campaign import campaign_lock


def test_only_one_campaign_can_write_a_run_directory(tmp_path):
    with campaign_lock(tmp_path):
        with pytest.raises(RuntimeError, match="Another campaign"):
            with campaign_lock(tmp_path):
                pass
    with campaign_lock(tmp_path):
        pass
