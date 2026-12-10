# Telecom sample (one day)

A small part of the OpenRCA Telecom dataset (about 40 MB instead of about 17 GB). It lets you run v4 without
downloading the full data.

| File | Content |
|---|---|
| `Telecom/query.csv` | the 6 queries about April 11, 2020 (rows 0–5 of the full `query.csv`) |
| `Telecom/record.csv` | the 6 faults of that day (ground truth) |
| `Telecom/telemetry/2020_04_11/metric/` | all metric files of that day, unchanged |

Traces are left out because v4 does not read them. The whole day of metrics is kept because the detector uses
the full day as the normal baseline. With this sample, `detect_changes` gives exactly the same output as with the
full data.

The folder must be named `Telecom`. The agent uses the folder name to find the dataset's candidate list in OpenRCA.

## Run
From the project root:
```bash
python3 v4_telecom/mini-agent-4.py v4_telecom/data_sample/Telecom 0 6
```
Results go to `v4_telecom/result_telecom_data_sample.csv` and the log to `v4_telecom/log_telecom_data_sample.txt`,
separate from the full-data run. The 6 queries use about 150–200 requests, which fits in one day of the Gemini
free tier.
