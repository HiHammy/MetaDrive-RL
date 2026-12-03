Agent C — LSTM Runtime Audit

This diagnostic performs no training, does not alter saved checkpoints, and does not access the reserved scenarios 2000–2099. It checks that RecurrentPPO/SB3-contrib uses episode-start indicators, source snapshots, trained model shapes/metadata, and actual hidden-state reset behavior on validation scenario 1000.

To run from PowerShell inside C:\Projects\MetaDriveRL:

  Expand-Archive "$HOME\Downloads\AgentC_LSTM_Runtime_Audit.zip" -DestinationPath ".\agent_c" -Force
  .\.venv\Scripts\python.exe -m agent_c.audit_agent_c_lstm_runtime

EXPECTED: AUDIT SUMMARY: PASS, with no or explained warnings.
Copy full audit output to ChatGPT, especially FAIL or WARNING lines.
The JSON report is saved under results\agent_c\diagnostics\lstm_runtime_audit_<timestamp>.json.

Note: Automated checks are not a proof that RecurrentPPO optimization is stable or correct in all edge cases.
