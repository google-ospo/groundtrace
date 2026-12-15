# GroundTrace

GroundTrace checks whether your documentation URL shows up and gets used when a search-grounded GenAI (Gemini with Google Search Grounding) answers a user prompt.

## How It Works

GroundTrace runs a 2-step flow using a single `GEMINI_API_KEY`:

1. **Step 1: Did the GenAI use your URL?** Sends the user prompt to `gemini-flash-latest` (with default `HIGH` thinking and `google_search` grounding enabled) and captures:
   - The search query Gemini emitted (`webSearchQueries`, or notes if Gemini answered without searching)
   - Both grounded citations (`groundingChunks`) and any `https://...` URLs written directly in the response text
   - The model's response text
2. **Step 2: Did your URL show up in the search?** Runs a fast search probe on `gemini-flash-lite-latest` (`thinkingLevel=LOW`) asking it to run a Google Search for Step 1's query (or the original prompt if Step 1 did not emit a search query) and list/cite the top web pages returned.

Every run lands in one of **3 buckets**:
- **`SHOWED_UP_AND_USED`**: Your URL showed up in the search and the GenAI used it.
- **`SHOWED_UP_NOT_USED`**: Your URL showed up in the search and the GenAI didn't use it (displays the URLs that showed up alongside what the GenAI used instead).
- **`DID_NOT_SHOW_UP`**: Your URL did not show up in the search for the query the GenAI ran.

## Quickstart

### 1. Run Offline Demo (No API Key Needed)

Run all 3 simulated outcome buckets offline:

```bash
PYTHONPATH=. python3 -m groundtrace demo
```

### 2. Run Against the Live Gemini API (`--live`)

Running a live audit only requires one environment variable (`GEMINI_API_KEY`):

1. **Get a `GEMINI_API_KEY`:**
   * Go to [Google AI Studio API Keys](https://aistudio.google.com/apikey) and click **Create API key**.
   * Export it in your terminal:
     ```bash
     export GEMINI_API_KEY="your-gemini-api-key"
     ```

2. **Run the live audit:**
   ```bash
   PYTHONPATH=. python3 -m groundtrace audit \
     --prompt "how do I make a cloud project" \
     --url "https://cloud.google.com/resource-manager/docs/creating-managing-projects" \
     --live
   ```

### 3. Sample Output

```text
Prompt: how do I make a cloud project
Target URL: https://cloud.google.com/resource-manager/docs/creating-managing-projects

Step 1: Gemini Grounded Search
  Search query GenAI used: "google cloud console create project steps"
  URLs GenAI used:
    - https://medium.com/devops-daily/easy-gcp-setup-2020
  GenAI response:
    To create a Google Cloud project, open console.cloud.google.com, click 'Create Project' in the top bar, name your project, and click Submit.

Step 2: Search Results for "google cloud console create project steps"
  #1 https://medium.com/devops-daily/easy-gcp-setup-2020 (Easy Google Cloud Setup in 3 Steps)
  #2 https://cloud.google.com/resource-manager/docs/creating-managing-projects (Creating and Managing Projects | Google Cloud Documentation)  <-- YOUR URL

Outcome: SHOWED_UP_NOT_USED
Your URL showed up in the search (rank #2) and the GenAI didn't use it.

What the GenAI used instead:
  - https://medium.com/devops-daily/easy-gcp-setup-2020
```

## Testing and Custom Clients

Run the unit test suite using Python's built-in `unittest` runner:

```bash
python3 -m unittest discover -s tests -v
```

To plug in a custom search-grounded agent or search provider, subclass `BaseGroundedAgentClient` (Step 1) or `BaseSearchClient` (Step 2) in `groundtrace/clients.py` and pass your client instances to `audit.run_audit()`.

## Privacy, Telemetry, and Terms of Use

- **No Telemetry or Data Collection:** This software runs locally in your environment. It does not collect, store, or transmit usage telemetry, analytics, or personal data to Google.
- **Bring-Your-Own Credentials (`--live`):** When configured to call the Google Gemini API with Google Search Grounding (`--live`) using your own `GEMINI_API_KEY`, requests are sent directly from your local environment to `generativelanguage.googleapis.com` and are governed by the [Gemini API Additional Terms of Service](https://ai.google.dev/gemini-api/terms), the [Google Cloud Service Terms](https://cloud.google.com/terms/service-terms), and the [Google Privacy Policy](https://policies.google.com/privacy).
- **Discontinuing Use / Uninstallation:** To stop using this software, uninstall the local package (`pip uninstall groundtrace`), delete your local clone of the repository, and revoke any API keys you created in [Google AI Studio](https://aistudio.google.com/apikey) or the Google Cloud Console.

## License and Disclaimers

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE) for details.

This project is intended for demonstration purposes only. It is not intended for use in a production environment. This project is not intended for active development. Issues and contributions are handled on a best effort basis.

Eligibility for the [Google Open Source Software Vulnerability Rewards Program](https://bughunters.google.com/open-source-security) is determined by the [Google Open Source Software Vulnerability Reward Program Rules](https://bughunters.google.com/about/rules/open-source/google-open-source-software-vulnerability-reward-program-rules).
