"""A complete observation of this fused chain outranks receiver dropout.

Unrelated receiver traffic cannot serve as a reference. A reference must
observe every real event in this chain, both consecutive terminal groups,
and have a fully observed tail lookahead window containing raw signals.
"""
def tail_references(sequence,events,slots,checks,enabled):
    references=[]
    if not enabled or len(sequence)<2:return references
    pair=sequence[-2:]
    consecutive=slots[pair[1]]-slots[pair[0]]==1
    for check in checks:
        pf=str(check['platform_id'])
        observed=[eid for eid in sequence if pf in str(events[eid]['platforms']).split('|')]
        complete=len(observed)==len(sequence)
        terminal=consecutive and all(eid in observed for eid in pair)
        check.update(observed_chain_groups=len(observed),observes_complete_chain=complete,
                     observes_consecutive_terminal_pair=terminal)
        accepted=bool(complete and terminal and check['full_window'] and check['signals']>0)
        check['complete_tail_reference']=accepted
        if accepted:references.append(pf)
    return references
