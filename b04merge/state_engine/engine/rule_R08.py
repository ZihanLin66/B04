"""Run the current shared rules on R08; inference never reads state labels.

R08 feature adaptation is inferred from the observed R08 waveforms only:
  * 16 pulses per CPI: every gap-free RF jump above 20 MHz and every PW band
    switch sits on a 16-pulse grid, and both odd and even multiples of 16
    occur, so the CPI is 16 pulses (not 32, 64 or 128).
  * three PW bands 0.9/1.0/1.1, 1.4/1.5/1.6, 1.9/2.0/2.1 us (band step 0.5);
    true coarse and fine tracking pulses are confined to 0.9-1.1 us, which is
    used as the tracking candidate band by transfer assumption.
  * PRI takes discrete levels between 0.52 and 0.86 ms and is exactly constant
    inside a CPI, so mean PRI with a ten percent relative tolerance is used,
    as for R05/R06/R07.
State labels are not used to choose any of these settings.
"""
import argparse, hashlib
import numpy as np
import rule_R01 as engine


def configure():
    original = dict(engine.CONFIG)
    engine.OUT = engine.HERE / 'rule_R08_PRI_both_overlap_routes_tail_aligned_continuous_platform_final_merge'
    engine.CONFIG.update({'class': 'R08', 'tracking_pw_us': [.9, 1., 1.1],
        'search_head_pw_limit_us': 1.2, 'pw_band_step_us': .5,
        'max_pulses_per_CPI': 16,
        'CPI_duration_policy': '16 * within-group median PRI; natural RF/time runs are multiples of 16 pulses apart from the recording-cutoff fragment.',
        'search_head_pw_policy': 'Starting search PW must be finite, positive and strictly below 1.2 us, i.e. inside the R08 narrow 0.9/1.0/1.1 us band below the middle 1.4/1.5/1.6 us band.',
        'scope': ('Current shared temporal rules transferred to R08. Feature-only adaptation: '
                  '16-pulse CPI and PW bands 0.9/1.0/1.1, 1.4/1.5/1.6, 1.9/2.0/2.1 us. '
                  'The narrowest band is used as tracking candidate by transfer assumption; '
                  'state labels are not used to choose it. Half-source-CPI ordinary tolerance, '
                  'mean-PRI relative matching at ten percent for the observed discrete PRI levels, '
                  'both PRI guards, overlap-route resolution and complete-platform tail alignment are '
                  'inherited. Separated-member entry confirmation through unique within-receiver '
                  'amplitude continuity across the first four overlap rounds and the confirmed-route '
                  'guard are inherited from the shared R05/R06 work. Only 0/1/2 are emitted. '
                  'Exploratory training-data evaluation, not an unseen test score.')})
    engine.CONFIG.update(PRI_comparison_statistic='mean', PRI_relative_tolerance=.1,
        pulse_group_max_members=None,
        amplitude_member_entry_first=True,
        protect_confirmed_member_routes=True,
        pulse_group_adjacency_cpi_fraction=0.25, pulse_group_adjacency_reference_pulses=32, cross_platform_pw_policy='band',
        adaptive_min_chain_enabled=True, min_chain_density_window_s=2.,
        min_chain_density_boundaries=[5., 15.], min_chain_density_lengths=[3, 5, 8])
    engine.CONFIG['pulse_group_policy'] += (' R08 overlap confirmation additionally allows a unique binary '
        'within-receiver amplitude continuity match when platform-only identity is ambiguous. All old '
        'members and unmatched routes must remain uniquely supported throughout the confirmation window; '
        'the added member must be amplitude-separated. No closest-amplitude ranking is used. '
        'Later local windows preserve unique same-platform amplitude/PRI continuations of confirmed members, '
        'including the remaining member when an overlap ends.')
    return original


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=['predict', 'evaluate', 'all'], default='all')
    args = parser.parse_args(); original = configure()
    if args.stage in ['predict', 'all']:
        load = np.load
        def guarded_load(path, *a, **kw):
            if str(path).endswith('_y.npy'):
                raise AssertionError('Truth requested during inference')
            return load(path, *a, **kw)
        try:
            np.load = guarded_load; engine.predict()
        finally:
            np.load = load
        engine.dump(engine.OUT / 'transfer_audit.json', dict(
            source_class='R01', destination_class='R08', source_version=original['version'],
            changed_config_keys=sorted(k for k in original if original[k] != engine.CONFIG[k]),
            truth_load_guard_passed=True, nominal_CPI_pulses=16, tracking_pw_us=[.9, 1., 1.1],
            cadence_tolerance_mode=engine.CONFIG['cadence_tolerance_mode'],
            temporal_rules_inherited_unchanged=False,
            R08_amplitude_member_entry_enabled=True,
            confirmed_member_route_guard_enabled=True,
            allowed_states=[0, 1, 2],
            variable_member_routes=False, preserve_member_prefix_order=False,
            engine_sha256=hashlib.sha256((engine.HERE / 'rule_R01.py').read_bytes()).hexdigest()))
    if args.stage in ['evaluate', 'all']:
        engine.evaluate()


if __name__ == '__main__':
    main()
