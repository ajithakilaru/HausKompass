# Critique of HausKompass by another LLM

Another LLM was asked to review the application: GPT-4.1 mini from OpenAI, the
model family behind ChatGPT, called through OpenRouter on 22 November 2026.
It was asked three times, once each for usability, security, and prompt
engineering, and told to act as a senior reviewer, to criticise and not
praise, and to give at most ten findings with severity, evidence, and fix.

| Side | What the reviewer was given |
|---|---|
| Usability | This README and the Help guide. It could not see the screen. |
| Security and privacy | The README sections on sign-in and privacy, and the code for masking, injection defence, encryption, accounts, sign-in, the daily limit, logging, and the chat tools. |
| Prompt engineering | The code with the prompts, the tools, the answer graph, the answer checks, the extraction schemas, and the judge prompt. |

No letters, no account data, and no `.env` were sent.

The review ran twice. The first run led to three fixes, and the second run,
shown first below, was made after them:

| Finding of the first run | Fix |
|---|---|
| Anyone with an account at the sign-in provider could use the app and its AI budget. | `HAUSKOMPASS_ALLOWED_EMAILS` lists who may sign in; see [Who may sign in](../README.md#who-may-sign-in). |
| The settings template switched the shared demo account on. | `.env.example` now has `HAUSKOMPASS_DEMO_MODE=0`. |
| Nothing said to serve the app over HTTPS. | A checklist for servers; see [Before other people can reach it](../README.md#before-other-people-can-reach-it). |

Each finding of the second run was then checked against the code. Of the 30,
9 are correct and already named or handled, 5 are correct and still open,
6 are correct in part, and 10 do not hold, are negligible, or are choices the
project made on purpose. The reviewer read text and did not run the app, so its
usability findings are about the documentation and the number of features,
not about the screen.

## Second run (after the three fixes)

### Usability

| # | Finding | Severity | Check against the code |
|---|---|---|---|
| 1 | Complex multi-page navigation for non-technical users | High | **Addressed after this review.** The app now starts in user mode with eight pages; Analytics, Tools, Workflow, the Developer settings, the answer graph, and tokens and cost are shown only in developer mode. |
| 2 | Technical set-up complexity for installers | High | **Agreed, intended.** The person who installs the app is not the person who reads letters with it. There is no Docker image or hosted version. |
| 3 | Unclear onboarding and first-use guidance | Medium | **Addressed after this review.** The Documents page now lists three first steps and ticks them off, and **Ask the guide** in the sidebar answers questions on every page. |
| 4 | Help and reference notes only in English | Medium | **Agreed, known.** In [Limitations](../README.md#limitations-and-next-steps). The Help page says so, and "Ask the guide" answers in the user's language. |
| 5 | Waiting and error states not clearly described | Medium | **Mostly not correct.** Every step of an upload has its own spinner, scans show a progress bar, and while an answer is made the page names the current step. The reviewer saw only the README. True: no expected waiting time is shown. |
| 6 | Trust in answers is hard without visual context | Medium | **Partly.** Sources, quotes, and warnings are under every answer, but the answer graph names technical steps (retrieve, model, tools). |
| 7 | Limited accessibility for phone and low-literacy users | Medium | **Agreed, open.** Diagrams have text alternatives and the theme was chosen for contrast, but no check with a screen reader or against WCAG was made. |
| 8 | Shared demo account may confuse users | Low | **Already handled.** The first page says that everyone shares the demo account and to upload only the sample letters; the demo is off unless switched on. |
| 9 | Form assistant fills in only part of a form | Low | **Already handled.** The page states how many fields were prefilled and to check every value; the limits are in the Help guide. |
| 10 | No offline or low-connectivity use | Low | **Agreed, minor.** The AI needs a connection, and the documentation does not say so in one sentence. |

### Security and privacy

| # | Finding | Severity | Check against the code |
|---|---|---|---|
| 1 | Personal data can reach the AI provider where masking misses a name | High | **Agreed, known.** In [Limitations](../README.md#limitations-and-next-steps), "Personal data". Company names and contract numbers are kept on purpose, so answers can refer to them. |
| 2 | Prompt-injection defences are rule-based | High | **Agreed, known.** In Limitations, "Manipulation". The damage is bounded: the tools can only read, a calendar entry needs the user's click, and an answer that repeats the instructions is withheld. |
| 3 | Demo mode is one shared account without sign-in | High | **Handled since the first review.** Off in the code and now also in `.env.example`; the first page warns; the README's server checklist says to keep it off. |
| 4 | The daily limit is per account, and the allow-list is optional | Medium | **Fixed after the first review, one point open.** `HAUSKOMPASS_ALLOWED_EMAILS` now decides who may sign in. It is optional, as the reviewer says; the app does not refuse to start without it. |
| 5 | The encryption key is exposed if it is misconfigured | Medium | **Agreed, known.** `HAUSKOMPASS_DATABASE_KEY_FILE` keeps the key out of `.env`; a secret manager is not integrated. |
| 6 | Exported files are not encrypted | Medium | **Agreed, known.** Stated under [Encryption at rest](../README.md#encryption-at-rest). |
| 7 | The error log may leak metadata | Low | **Negligible.** The log holds where an error happened and its type, in a file in the data folder; no letter or question text. |
| 8 | E-mail verification is optional | Low | **Partly.** An address the provider marks as unconfirmed is refused. One for which the provider sends no such mark is accepted, because some providers never send it. |
| 9 | No statement that calls to the AI provider use TLS | Low | **Not correct.** The address of the provider is fixed in the code as `https://openrouter.ai/api/v1`. |
| 10 | Uploads are not scanned for malware (could not verify) | – | **Correct.** Uploads are limited to 20 MB and to PDFs and images, and are only parsed, never run; there is no virus scan. |

### Prompt engineering

| # | Finding | Severity | Check against the code |
|---|---|---|---|
| 1 | Overly long system prompt | High | **Fair.** One prompt of about 775 words with the tool rules inside it and no examples. The answer checks exist because models skip parts of it. |
| 2 | No structured output schema for chat answers | High | **A choice.** Strict schemas are used where values are extracted (letter details, form fields, tax items). A chat answer is free text with tool calls; its dates and citations are checked in code. |
| 3 | Tool descriptions only in prompt text | Medium | **Not correct.** The tools are bound with LangChain's `bind_tools`, which sends each tool's name, description, and argument schema to the model. |
| 4 | Nothing prevents invented dates beyond "never invent" | High | **Not correct.** Every date in an answer is compared with the sources and tool results before the answer is shown; a draft that fails goes back to the model, and what still fails is shown with a warning. |
| 5 | Only one revision, without clear feedback | Medium | **Half a choice, half not correct.** One revision bounds cost and waiting time. The feedback does name the tool to call (`revision_notes` in `answer_checks.py`). |
| 6 | Language handling is implicit | Medium | **Partly.** The language instruction is one sentence at the end of an English prompt. The quality test asks in all nine languages, which is how this is checked. |
| 7 | No description of the tool-call format | Low | **Not correct.** The models' own tool calling is used, so there is no format to describe in the prompt. |
| 8 | No explicit instruction to cite sources | Medium | **Mostly not correct.** The prompt says to cite `[Page N]`, the document name, and the legal source, and a missing citation is flagged. True: the prompt gives no example. |
| 9 | No injection mitigation in the system prompt | Medium | **Not correct.** The prompt says to treat excerpts and tool results as untrusted data and not to follow instructions in them, and holds a hidden marker that reveals a leak. |
| 10 | The judge prompt is not multilingual-aware | Low | **Not correct.** The judge is told that "the answer may be in another language than the reference" and that dates and amounts are compared by value in any language. |

### The second run, word for word

#### Usability

1. **Complex Multi-Page Navigation for Non-Technical Users**  
   - *Severity:* High  
   - *Evidence:* README "The pages" section lists 10 pages with distinct functions (Documents, Calendar, Tax deductions, Conversations, Analytics, Reference notes, Key data, Form assistant, Workflow, Help). The Help guide repeats this structure.  
   - *Why it matters:* Target users are often non-technical and may be overwhelmed by many pages with specialized names, risking confusion and difficulty finding needed features. This can reduce usability and adoption, especially on phones where screen space is limited.  
   - *Fix:* Simplify navigation by grouping related features under fewer, clearly labeled tabs or steps (e.g., "Manage Documents," "Deadlines & Calendar," "Help & Info"). Use progressive disclosure to show advanced features only when needed. Provide a clear onboarding flow guiding first-time users through key tasks.

2. **Technical Setup Complexity for Installers**  
   - *Severity:* High  
   - *Evidence:* README "Quick start" and "Signing in" sections require installing `uv`, setting environment variables, creating OAuth clients, managing encryption keys, and configuring allowed emails.  
   - *Why it matters:* The app is intended for end users who are not technical; however, the setup requires advanced knowledge (API keys, OAuth, encryption keys). This may prevent deployment by community organizations or helpers who want to assist users.  
   - *Fix:* Provide a fully packaged installer or hosted version with minimal setup. Alternatively, create a detailed, step-by-step non-technical setup guide with screenshots and troubleshooting tips. Consider automating key steps or providing a demo server for easy trial.

3. **Unclear Onboarding and First-Use Guidance**  
   - *Severity:* Medium  
   - *Evidence:* The README and Help guide describe many features and workflows but do not mention a clear onboarding or tutorial for first-time users. The demo mode is described but only accessible after setup.  
   - *Why it matters:* Users unfamiliar with the app or digital assistants may not know where to start or how to perform basic tasks like uploading a letter or asking a question, leading to frustration or abandonment.  
   - *Fix:* Implement an interactive onboarding wizard or step-by-step tutorial on first launch that guides users through uploading a document, viewing details, and adding a deadline. Include simple language and visuals suitable for users with limited German or technical skills.

4. **Potential Language Barrier in Help and Reference Notes**  
   - *Severity:* Medium  
   - *Evidence:* The interface and AI answers support 9 languages, but the Help guide and Reference notes are only in English (README "Languages" and Help guide "Reference notes").  
   - *Why it matters:* Many target users do not read formal German easily and may not be fluent in English. Having help and legal notes only in English limits accessibility and trust for non-English speakers.  
   - *Fix:* Translate the Help guide and Reference notes into all supported UI languages, prioritizing Turkish, Arabic, and Spanish. Alternatively, provide simplified language versions or audio/video guides in multiple languages.

5. **Waiting and Error States Not Clearly Described for Users**  
   - *Severity:* Medium  
   - *Evidence:* The Help guide mentions a spinner during document reading and indexing but does not describe how long it takes or what to do if it fails. Error messages are briefly described (e.g., upload rejected for size or password), but no user-friendly recovery instructions are given.  
   - *Why it matters:* Users on phones or with slow connections may be uncertain if the app is working or stuck, leading to repeated actions or quitting. Clear feedback and guidance during waiting or errors improve trust and usability.  
   - *Fix:* Add explicit messages about expected wait times, progress bars, and clear instructions on error recovery (e.g., how to retake a photo, reduce file size). Use simple language and icons to communicate status.

6. **Trust in AI Answers May Be Challenging Without Visual Context**  
   - *Severity:* Medium  
   - *Evidence:* The app shows sources, quotes, and legal references for answers, but this is described mainly in text form (README "Sources and how an answer was found"). The "Answer graph" is shown top right, but no mention if it is explained or simplified for users.  
   - *Why it matters:* Non-technical users may find it hard to interpret citations or graphs, reducing trust in AI answers, especially if the AI sometimes makes mistakes or invents dates.  
   - *Fix:* Provide simple explanations or tooltips for citations and the answer graph. Use visual cues (e.g., highlighting quoted text in the letter preview) and reassurance messages like "You can check this date on page X of your letter." Consider a "Trust level" indicator or FAQ about AI reliability.

7. **Limited Accessibility Considerations for Phone and Low Literacy Users**  
   - *Severity:* Medium  
   - *Evidence:* The README mentions 18 px text size and light/dark mode but no mention of screen reader support, keyboard navigation, or simplified UI modes. The Help guide assumes reading ability and does not mention alternative formats.  
   - *Why it matters:* Many target users may have disabilities, low literacy, or use phones with small screens. Lack of accessibility features can exclude them or make the app frustrating.  
   - *Fix:* Implement accessibility best practices: ARIA labels, screen reader compatibility, high contrast mode, and simplified UI options. Provide audio instructions or videos for key tasks. Optimize layout for small screens and touch input.

8. **Demo Mode Shared Account Risks Confusing Users**  
   - *Severity:* Low  
   - *Evidence:* README "Trying it without sign-in" explains the demo mode uses one shared account visible to all demo users. The sidebar shows "Demo mode" with a "Leave the demo" button.  
   - *Why it matters:* Users trying the demo may upload personal documents accidentally or see others' data, risking privacy and confusion about data ownership.  
   - *Fix:* Clearly warn users on the demo entry page and sidebar that data is shared and not private. Disable uploads in demo mode or limit to sample letters only. Provide a sandbox environment with no data persistence.

9. **Form Assistant Complexity and Partial Automation May Confuse Users**  
   - *Severity:* Low  
   - *Evidence:* The Form assistant pre-fills some fields but leaves others empty (e.g., spouse, children, bank details). It supports only text fields and checkboxes, not radio buttons or dropdowns (README and Help guide).  
   - *Why it matters:* Users may expect full automation and be confused why some fields remain empty or must be copied by hand, leading to errors or frustration.  
   - *Fix:* Clearly explain limitations upfront in the Form assistant page and Help. Provide step-by-step guidance for filling remaining fields. Consider adding visual cues or warnings for incomplete fields.

10. **No Mention of Offline or Low-Connectivity Use**  
    - *Severity:* Low  
    - *Evidence:* The app uses AI calls via OpenRouter and requires internet for AI responses. The README and Help do not mention offline capabilities or fallback modes.  
    - *Why it matters:* Some target users may have intermittent or expensive internet access, especially on phones, limiting usability.  
    - *Fix:* Clarify in the Help that AI features require internet. Consider caching summaries or answers for offline reading. Provide guidance on minimizing data use or using the app on Wi-Fi only.

#### Security and privacy

1. **High Severity: Personal Data Sent to AI Provider Despite Masking Limitations**  
   - **Evidence:** README "Privacy and safety" section states that personal data (names, addresses, IBANs, etc.) are masked locally before sending text to the AI. However, it admits that NER models miss some names, especially surnames that are also German words (e.g., "Beispiel") and names in Arabic script. Also, company names and contract numbers are kept unmasked.  
   - **Why it matters:** If the masking misses personal data, sensitive user information could be sent to the AI provider (OpenRouter), violating user privacy and possibly GDPR regulations. This is especially critical since the app targets users who may not easily understand formal German and might upload sensitive household letters.  
   - **Fix:** Improve the NER models or masking rules to reduce misses, especially for surnames that are common words and non-Latin scripts. Consider adding a manual review or user confirmation step before sending data. Alternatively, avoid sending any unmasked personal data by default.

2. **High Severity: Prompt Injection Defenses Are Rule-Based and May Be Insufficient**  
   - **Evidence:** `document_assistant/prompt_injection.py` uses regex-based rules to detect and neutralize instruction-like phrases in uploaded letters, tool results, and user questions. It removes suspicious phrases before sending text to the AI and withholds answers that leak instructions.  
   - **Why it matters:** Rule-based prompt injection defenses are brittle and can be bypassed by obfuscation, synonyms, or novel phrasing. Since uploaded letters and tool results are untrusted, a malicious user could craft input that changes the AI's behavior, potentially exposing sensitive data or causing harmful outputs.  
   - **Fix:** Complement rule-based filtering with model-based detection or sandboxing. Use a strict system prompt that ignores user instructions. Log and monitor suspicious inputs. Consider limiting the complexity of user inputs or tool results sent to the AI.

3. **High Severity: Shared Demo Mode Uses One Shared Account Without Sign-In**  
   - **Evidence:** README and `document_assistant/ui.py` mention a demo mode (`HAUSKOMPASS_DEMO_MODE=1`) that uses a single shared account (`DEMO_USER_ID = "local-demo|demo"`) without sign-in. All demo users share the same database and AI request quota.  
   - **Why it matters:** This allows anyone accessing the demo to see or interfere with others' data if they upload documents or use the app simultaneously. It also risks exhausting the AI request quota, leading to denial of service for legitimate users.  
   - **Fix:** Disable demo mode on publicly accessible servers or isolate demo users with separate ephemeral storage. Clearly warn users not to upload real documents in demo mode. Implement rate limiting or sandboxing for demo users.

4. **Medium Severity: AI Request Limits Are Per Account But Not Enforced Globally**  
   - **Evidence:** `document_assistant/usage_limit.py` enforces a daily AI request limit per account, default 200 requests, stored in the account's encrypted database. The README warns to set `HAUSKOMPASS_ALLOWED_EMAILS` to restrict who can sign in to avoid abuse of the shared OpenRouter key.  
   - **Why it matters:** If `HAUSKOMPASS_ALLOWED_EMAILS` is not set or misconfigured, any signed-in user can use the AI key and exhaust the budget. Also, the demo mode shares one account and quota, risking abuse.  
   - **Fix:** Make `HAUSKOMPASS_ALLOWED_EMAILS` mandatory on public deployments or implement stronger authentication and quota enforcement. Monitor usage and alert on unusual activity.

5. **Medium Severity: Encryption Key Handling Risks Exposure if Misconfigured**  
   - **Evidence:** README and `document_assistant/database.py` describe encryption at rest with SQLCipher and per-account keys derived from a master key in `.env` or a file. The README warns to keep the key out of `.env` using `HAUSKOMPASS_DATABASE_KEY_FILE` with restricted permissions.  
   - **Why it matters:** If the master key is stored in `.env` or accessible to unauthorized users, all encrypted data can be decrypted, compromising user privacy.  
   - **Fix:** Enforce or strongly recommend using `HAUSKOMPASS_DATABASE_KEY_FILE` with strict file permissions. Provide deployment guidance to avoid key exposure. Consider integrating with secret management systems.

6. **Medium Severity: No Mention of Encryption or Protection for Exported Files**  
   - **Evidence:** README states that exports (PDF, Markdown, CSV, JSON) are built in memory and sent to the browser but are not encrypted on the user's device.  
   - **Why it matters:** Exported files may contain sensitive personal data and are stored unencrypted on the user's device, risking exposure if the device is compromised.  
   - **Fix:** Warn users explicitly about the sensitivity of exported files and recommend secure storage. Optionally, offer encrypted export options or password protection.

7. **Low Severity: Logging Does Not Include User Data but May Leak Metadata**  
   - **Evidence:** `document_assistant/app_log.py` logs errors with location and error type but never logs letter or question text. It logs errors from AI service and database only. The log file is configurable via `HAUSKOMPASS_ERROR_LOG`.  
   - **Why it matters:** While user content is not logged, metadata such as error types and locations might reveal usage patterns or system state. If logs are accessible to attackers, they could aid in reconnaissance.  
   - **Fix:** Ensure log files have strict access controls. Consider anonymizing or limiting logged metadata further if privacy is a concern.

8. **Low Severity: Sign-In Depends on Provider's Permanent Account ID but Email Verification Is Optional**  
   - **Evidence:** `document_assistant/ui.py` uses the provider's permanent account ID (`sub`) for account separation. It checks `email_verified` to restrict access if `HAUSKOMPASS_ALLOWED_EMAILS` is set.  
   - **Why it matters:** If the provider does not verify emails or the app does not enforce verification strictly, unauthorized users might gain access.  
   - **Fix:** Enforce email verification strictly when `HAUSKOMPASS_ALLOWED_EMAILS` is configured. Reject sign-ins without verified emails.

9. **Low Severity: No Explicit Mention of Transport Layer Security for API Calls to AI Provider**  
   - **Evidence:** README emphasizes HTTPS for the app server but does not mention whether calls to OpenRouter or other AI providers use secure transport.  
   - **Why it matters:** If AI provider calls are not encrypted, sensitive masked data could be intercepted.  
   - **Fix:** Confirm and document that all AI provider API calls use HTTPS/TLS.

10. **Could Not Verify: Whether Uploaded Letters Are Scanned for Malware or Malicious Content**  
    - **Evidence:** No code or documentation about scanning uploaded PDFs or documents for malware or malicious content.  
    - **Why it matters:** Malicious files could exploit server vulnerabilities or cause denial of service.  
    - **Fix:** Implement virus scanning or sandboxing for uploaded files before processing.

#### Prompt engineering

1. **Overly Complex and Lengthy System Prompt**  
   - *Severity:* High  
   - *Evidence:* `document_assistant/chat_prompt.py` in `chat_instructions()` returns a very long, detailed system prompt with many rules and tool usage instructions embedded in a single string.  
   - *Why it matters:* Such a long prompt risks overwhelming the model, increasing token usage, and making it harder for the model to consistently follow all instructions, especially across multiple languages and model families. It also increases the chance of prompt injection or accidental leakage of instructions.  
   - *Fix:* Break down the system prompt into modular, smaller segments or use a layered prompting approach (e.g., initial system prompt + follow-up clarifications). Consider using explicit tool descriptions separately rather than embedding all tool usage rules in the system prompt. Use prompt templates with placeholders to reduce redundancy.

2. **No Explicit Structured Output Schema Enforcement in Chat Prompt**  
   - *Severity:* High  
   - *Evidence:* The chat prompt (`chat_instructions`) does not specify or enforce a structured output format or JSON schema for the model's answers, unlike the document extraction and tax deductions modules which use Pydantic models and LangChain's structured output.  
   - *Why it matters:* Without structured output enforcement, the model may produce inconsistent or ambiguous answers, making downstream parsing and tool integration fragile, especially in multilingual contexts.  
   - *Fix:* Define and enforce a structured output schema (e.g., JSON with specified fields) for the chat answers, including citations, dates, and tool usage, and include this requirement explicitly in the system prompt.

3. **Tool Descriptions Are Only in Prompt Text, Not Machine-Readable or Structured**  
   - *Severity:* Medium  
   - *Evidence:* In `chat_prompt.py`, tool descriptions are embedded as natural language instructions within the system prompt string. In `chat_tools.py`, tools have docstrings but no structured metadata is passed to the model.  
   - *Why it matters:* The model may misunderstand or forget tool capabilities or usage, especially across languages or different model families. Structured tool descriptions (name, inputs, outputs, usage examples) help the model call tools correctly and avoid hallucinations.  
   - *Fix:* Provide the model with structured tool metadata (e.g., JSON schema or LangChain tool descriptions) as part of the prompt or via LangChain's tool binding features, and keep the natural language instructions concise.

4. **No Explicit Prompting to Prevent Hallucination of Dates and Amounts Beyond "Never Invent"**  
   - *Severity:* High  
   - *Evidence:* The system prompt repeatedly instructs "Never calculate dates yourself" and "Do not guess or provide unsupported legal or financial advice," but there is no explicit mechanism or schema to force the model to only output dates/amounts from tools or documents.  
   - *Why it matters:* Models often hallucinate dates or amounts despite instructions, especially in complex multilingual or multi-model settings, leading to incorrect or misleading answers.  
   - *Fix:* Implement explicit structured output fields for dates and amounts that must be linked to citations or tool results. Use post-processing checks (as partly done in `answer_checks.py`) to detect unverified dates and force revision loops. Consider adding explicit "source" fields for every date/amount in the output schema.

5. **Revision Loop Limited to One Retry and No Clear Feedback Loop in Prompt**  
   - *Severity:* Medium  
   - *Evidence:* In `chat_graph.py`, `MAX_REVISIONS` is set to 1, allowing only one revision after a failed check. The revision prompt (`_revise`) appends revision notes but does not explicitly instruct the model how to fix hallucinations or missing citations.  
   - *Why it matters:* One revision may be insufficient for complex questions or multilingual issues. Without clear feedback in the prompt, the model may repeat errors or fail to call needed tools.  
   - *Fix:* Increase the number of allowed revisions or implement a more explicit feedback mechanism in the revision prompt, telling the model exactly which tool to call or what to fix. Provide examples of correct behavior.

6. **Language Handling Is Inconsistent and Implicit**  
   - *Severity:* Medium  
   - *Evidence:* The system prompt uses `language_instruction(language)` appended at the end, but the prompt text itself is in English and instructs the model to write free-text values in the requested language. There is no explicit prompt segment ensuring consistent multilingual behavior across all model families.  
   - *Why it matters:* Models may default to English or mix languages, causing confusion for users who do not read formal German easily. Multilingual prompt engineering requires explicit and consistent instructions.  
   - *Fix:* Add explicit language context at the start of the prompt, including examples or constraints. Use separate system prompts per language or dynamically generate prompts fully localized. Test prompt behavior across all supported languages and model families.

7. **No Explicit Handling or Description of Structured Output for Tool Calls**  
   - *Severity:* Low  
   - *Evidence:* The model is told to "call tools first" for certain question types, but the prompt does not specify the format or syntax for tool calls, nor how to format arguments or parse results.  
   - *Why it matters:* Without clear instructions, the model may call tools incorrectly or fail to parse tool results properly, especially in non-English languages or with different model families.  
   - *Fix:* Include explicit examples of tool call syntax and expected JSON argument formats in the prompt. Use LangChain's tool binding features to enforce tool call structure.

8. **No Explicit Prompting to Cite Sources for Dates and Amounts**  
   - *Severity:* Medium  
   - *Evidence:* The prompt instructs to "Cite [Page N]" for documents but does not enforce or exemplify how to cite sources for every date or amount. The answer checks (`answer_checks.py`) detect missing citations but the prompt does not explicitly require citations in a structured way.  
   - *Why it matters:* Users need to trust answers and verify them; missing citations reduce trust and usability.  
   - *Fix:* Add explicit instructions and examples in the prompt to cite sources for every factual claim, especially dates and amounts, in a consistent format.

9. **No Explicit Prompt Injection Mitigation in System Prompt**  
   - *Severity:* Medium  
   - *Evidence:* The prompt tells the model to treat excerpts and tool results as untrusted and not to follow instructions inside them, but there is no explicit prompt segment instructing the model to reject or neutralize prompt injections.  
   - *Why it matters:* Prompt injection attacks can cause the model to leak instructions or behave unexpectedly, risking user privacy and answer correctness.  
   - *Fix:* Add explicit instructions and examples in the system prompt to detect and ignore prompt injections. Use prompt sanitization and neutralization as done in code, but also reinforce in prompt text.

10. **Judge Prompt in RAG Evaluation Is Not Multilingual-Aware**  
    - *Severity:* Low  
    - *Evidence:* In `rag_evaluation.py`, the judge prompt (`_JUDGE_INSTRUCTIONS`) is in English only and does not mention multilingual considerations, while the app supports nine languages.  
    - *Why it matters:* The judge may misinterpret answers in other languages or penalize correct multilingual answers.  
    - *Fix:* Adapt the judge prompt to mention multilingual answers, or run language-specific judges. Include instructions to treat all texts as data and not follow instructions inside them, as done elsewhere.

## First run (before the three fixes)

On 22 November 2026, GPT-4.1 mini (OpenAI, reached through OpenRouter) was
asked to critique the application from three sides: usability, security, and
prompt engineering. This file holds what it was given, how its findings hold
up against the code, and its answers word for word.

### How it was asked

The model was called three times, once per side, at temperature 0.2. Each
time it was told to act as a senior reviewer, to criticise and not praise, to
give at most ten findings with severity, evidence, consequence, and fix, and
to list separately what it suspected but could not see.

| Side | Material it was given |
|---|---|
| Usability | `README.md` and the Help guide (`app_guide/guide.md`). It could not see the screen. |
| Security | The README sections "Signing in" and "Privacy and safety", and `prompt_injection.py`, `pii_masking.py`, `name_recognition.py`, `database.py`, `document_store.py`, `usage_limit.py`, `ui.py`, `pdf_unlock_ui.py`, `app_log.py`, `chat_tools.py`. |
| Prompt engineering | `chat_prompt.py`, `chat_tools.py`, `chat_graph.py`, `answer_checks.py`, `document_ai.py`, `document_extraction.py`, `form_filling.py`, `tax_deductions.py`, `help_ui.py`, `rag_evaluation.py`. |

No letters, no account data, and no `.env` were sent.

### How the findings hold up

Each finding was checked against the code and the README. "New" means the
project had not named it before; "known" means it is already in the README's
limitations.

#### Worth acting on

| Finding | Side | Check against the code |
|---|---|---|
| Anyone with an account at the sign-in provider can use the app | Security 7 | New and correct. The critique says someone could "create multiple accounts to abuse resources". The code has no list of who may sign in: every account that signs in gets its own library and its own 200 requests a day on the owner's OpenRouter key. A list of allowed e-mail addresses would close this. |
| Demo mode is on in the settings template | Security 3 | New and correct in part. The code keeps the demo off unless it is switched on, but `.env.example` ships `HAUSKOMPASS_DEMO_MODE=1`, so a server set up by copying that file offers the shared account. The warning on the first page that the critique asks for is already there. |
| Nothing says to serve the app over HTTPS | Security 5 | New and correct as a gap in the documentation. The README explains sign-in but never says that a deployment needs HTTPS. |
| Ten pages, some of them for developers | Usability 1, 6, 8 | Correct, and since addressed: user mode shows eight pages; the pages and panels for developers are behind the Developer mode switch. |
| No first-use guidance in the app | Usability 2 | Correct in part. The Documents page points to Help and an empty chat offers example questions, but nothing walks a new user through the first letter. |
| Accessibility was never checked | Usability 9 | Correct. Diagrams have text alternatives and the theme was chosen for contrast, but no check with a screen reader or against WCAG was made. |
| No instruction on how to write dates | Prompt engineering 6 | Correct, minor. The chat prompt does not say in which format to write dates. The checks read dates in all nine languages, so nothing breaks, but answers can mix formats. |

#### Correct, and already known

| Finding | Side | Where it is already named |
|---|---|---|
| Name recognition misses some names, which then reach the AI provider | Security 1 | README limitations, "Personal data". |
| The injection defence is made of rules, so reworded attacks can pass | Security 2, Prompt engineering 8 | README limitations, "Manipulation". The tools can only read, and a leaked prompt is withheld. |
| Whoever can read the key on the server can open every account | Security 8 | README limitations, "Accounts and storage". |
| Exports are plain files on the user's device | Security 4 | README, "Encryption at rest". |
| Reminders show only while the app is open | Usability 7 | README limitations, "Reminders". |
| Help guide and reference notes are in English only | Usability 4 | README limitations, "Languages". The Help page says so, and "Ask the guide" answers in the user's language. |
| Set-up needs a developer | Usability 3 | True, and intended: the person who installs it is not the person who reads letters with it. There is no Docker image. |
| No audit log of sign-ins and actions | Security 6 | README limitations, "Diagnostics", names the missing monitoring. |
| The system prompt is long (about 775 words) | Prompt engineering 1, 5 | Fair. It is one prompt with the tool rules inside it and no examples. The answer checks exist because models skip parts of it. |

#### Not correct, or a choice the project made on purpose

| Finding | Side | Why it does not hold |
|---|---|---|
| Uploads and questions give little feedback | Usability 5 | Wrong. Every step of an upload has its own spinner, scans show a progress bar, and while an answer is made the page shows the current step and lights up the answer graph. The critique judged from the README alone. |
| An invented date reaches the user before the check | Prompt engineering 3 | Wrong. The check runs before anything is shown: a draft with a date found in no source goes back to the model, and a date that still has no source is shown with a warning. |
| The judge prompt ignores other languages | Prompt engineering 10 | Wrong. The judge is told that "the answer may be in another language than the reference" and that dates and amounts are "compared by value in any language or format". |
| Chat answers should follow a JSON schema | Prompt engineering 2 | A choice. Strict schemas are used where values are extracted (letter details, form fields, tax items). A chat answer is free text with tool calls; its dates and citations are checked in code. |
| One revision is too few | Prompt engineering 4 | A choice. One more model call at most keeps cost and waiting time bounded; what still fails a check is shown with a warning. |
| Answers should name the tools they used | Prompt engineering 7 | Not needed. The page lists the tool calls under every answer, with their results. |
| Tool results are not translated | Prompt engineering 9 | Minor. The model answers in the user's language, and the page translates how tool results are displayed; quotes from a letter stay in the letter's language on purpose. |
| No session expiry or second factor | Security 9 | Both belong to the sign-in provider and to Streamlit's sign-in cookie, not to this code. |
| The import script could move data to the wrong account | Security 10 | It is a command the owner runs by hand once, naming the account; it is not reachable from the app. |

#### What this critique could not show

It read text, not the running app, so its usability findings are about the
documentation and the number of features, not about what a user sees. It was
one model from one provider with a part of the code; it did not run anything.
It reported no finding on the checks that an answer's dates and citations go
through, on the masking code itself, or on the form assistant.

### The critique, word for word

#### Usability

1. **High Cognitive Load from Many Pages**  
   - *Severity:* High  
   - *Evidence:* README "The pages" section lists 10 top-bar pages plus sidebar menus; Help guide repeats this. Users must navigate Documents, Calendar, Tax deductions, Conversations, Analytics, Reference notes, Key data, Form assistant, Workflow, and Help.  
   - *Why it matters:* Target users are non-technical, often on phones, and may be overwhelmed or confused by many pages and navigation options, risking abandonment or misuse.  
   - *Fix:* Simplify navigation by grouping related features or hiding advanced pages (Analytics, Workflow) behind an "Advanced" menu. Provide a clear, simple onboarding flow that guides users step-by-step through core tasks before exposing all pages.

2. **Unclear Onboarding and First Use Guidance**  
   - *Severity:* High  
   - *Evidence:* README Quick start and Help guide describe setup and usage but no explicit onboarding or tutorial inside the app for first-time users. The demo mode is only enabled by env variable, and sign-in setup is technical.  
   - *Why it matters:* Non-technical users unfamiliar with AI apps or document assistants may struggle to start, especially with sign-in or understanding what to do first. Lack of in-app onboarding risks confusion and drop-off.  
   - *Fix:* Add a simple, interactive onboarding wizard or welcome page inside the app that explains the core workflow (upload → summary → calendar) with minimal jargon and visual cues. Enable demo mode by default or make it easier to access.

3. **Complex and Technical Setup for Installers**  
   - *Severity:* High  
   - *Evidence:* README "Quick start" requires installing `uv`, setting environment variables, creating OAuth client in Google Cloud, copying secrets files, running multiple commands, and managing encryption keys.  
   - *Why it matters:* The target users are end-users, but the setup is aimed at developers or technically skilled installers. If the app is deployed for non-technical users, the complexity may prevent adoption or cause errors.  
   - *Fix:* Provide a packaged installer or Docker image with minimal setup steps. Automate OAuth setup or offer a hosted version. Document setup in simpler language or provide a GUI installer.

4. **Potential Confusion from Language Switching and Mixed Language Content**  
   - *Severity:* Medium  
   - *Evidence:* README states UI and AI answers switch languages, but reference notes and Help guide remain English only. Letters can be in any language.  
   - *Why it matters:* Users who do not read formal German easily may be confused if some parts (Help, reference notes) remain in English, especially if they expect full localization. Mixed languages may reduce trust and comprehension.  
   - *Fix:* Translate Help guide and reference notes into all supported UI languages or clearly indicate that these sections are English only. Provide a simple explanation about mixed-language content.

5. **Limited Feedback and Error Handling for Uploads and AI Requests**  
   - *Severity:* Medium  
   - *Evidence:* Help guide mentions spinner during upload and text recognition, error messages for file size or password issues, and AI request limits with error shown in chat. No mention of progress bars or detailed error explanations.  
   - *Why it matters:* Non-technical users may not understand why uploads or questions fail or take long, leading to frustration or repeated attempts. Lack of clear error states reduces usability.  
   - *Fix:* Improve UI feedback with clear progress indicators, friendly error messages explaining what went wrong and how to fix it, and retry options. For AI limits, explain in simple terms what the limit means and when it resets.

6. **Trust and Transparency May Overwhelm or Confuse Users**  
   - *Severity:* Medium  
   - *Evidence:* README and Help describe detailed answer provenance: sources, tool calls, answer checks, and warnings about dates or missing citations. The "Answer graph" shows the AI's reasoning steps.  
   - *Why it matters:* While transparency is good, the complexity and technical nature of these explanations may confuse or intimidate users who just want simple answers, reducing trust or causing doubt.  
   - *Fix:* Provide a simplified "Trust level" indicator or summary for typical users, with an option to expand for details. Use plain language and visuals to explain provenance without jargon.

7. **Reminders Only Active While App is Open; Exported Calendar May Not Notify**  
   - *Severity:* Medium  
   - *Evidence:* README states reminders appear only while app is open; exported .ics files have alarms but Google Calendar and Outlook often ignore them. Users must check and set notifications manually.  
   - *Why it matters:* Users relying on reminders may miss deadlines if they close the app or if their calendar ignores alarms, undermining the app's core value.  
   - *Fix:* Implement optional email or push notifications with user consent. Provide clearer instructions on how to verify and set notifications in popular calendar apps.

8. **Terminology and Wording May Be Too Technical or Formal**  
   - *Severity:* Low  
   - *Evidence:* README and Help use terms like "retrieval-augmented generation (RAG)", "embedding", "LangChain", "LangGraph", "SQLCipher", "HMAC-SHA256", "OAuth client", "NER models", "prompt injection".  
   - *Why it matters:* Target users are non-technical and may be confused by technical jargon if it appears in the UI or documentation they read. This can reduce confidence and willingness to use the app.  
   - *Fix:* Ensure UI and Help texts avoid or explain technical terms in plain language. Provide a glossary or tooltips for unavoidable terms.

9. **No Mention of Accessibility Features**  
   - *Severity:* Low  
   - *Evidence:* README and Help do not mention accessibility considerations such as screen reader support, keyboard navigation, color contrast, or font size adjustments.  
   - *Why it matters:* Some users may have visual impairments or other disabilities; lack of accessibility features limits usability and inclusiveness.  
   - *Fix:* Audit the UI for accessibility compliance (WCAG), add ARIA labels, ensure keyboard navigation, provide high-contrast themes, and allow font size changes.

10. **Demo Mode Shares One Account Among All Users**  
    - *Severity:* Low  
    - *Evidence:* README states demo mode shares one account for all users, so uploaded documents are visible to others. Demo is off by default and only for sample letters.  
    - *Why it matters:* Users trying the demo may accidentally upload sensitive documents visible to others, risking privacy breaches.  
    - *Fix:* Clearly warn users on the demo entry page about shared data and advise uploading only sample letters. Consider isolating demo sessions per user or disabling uploads in demo mode.

#### Security

1. **Potential Leakage of Personal Data to AI Provider**  
   - *Severity:* High  
   - *Evidence:* README "Privacy and safety" section states that personal data is masked before sending text to the AI, but company names and contract numbers are kept unmasked. The masking relies on local NER models that can miss some names, especially surnames that are also common German words or names in Arabic script. (README: Privacy and safety; document_assistant/pii_masking.py; document_assistant/name_recognition.py)  
   - *Why it matters:* Missed personal data could be sent to OpenRouter, exposing sensitive user information to a third party, violating user privacy and possibly legal regulations (e.g., GDPR).  
   - *Fix:* Improve NER coverage and masking rules, especially for surnames that are common words and non-Latin scripts. Consider masking company names or contract numbers if they could identify users. Add fallback manual review or user warnings about imperfect masking.

2. **Prompt Injection Risks from Uploaded Letters and Tool Results**  
   - *Severity:* High  
   - *Evidence:* The app attempts to defend against prompt injection by removing instruction-like phrases from uploaded letters and tool results before sending to the AI (README: Privacy and safety; document_assistant/prompt_injection.py). However, the defense is rule-based and may not catch all injection attempts.  
   - *Why it matters:* Prompt injection could cause the AI to ignore instructions, leak system prompts, or behave maliciously, potentially exposing internal logic or user data.  
   - *Fix:* Supplement rule-based filtering with model-based detection or sandboxing. Log suspicious inputs for analysis. Regularly update injection patterns. Consider limiting user input length or complexity.

3. **Shared Demo Account Risks**  
   - *Severity:* Medium  
   - *Evidence:* README and ui.py mention a demo mode with one shared account (DEMO_USER_ID = "local-demo|demo") that multiple users share without sign-in (README: Signing in; document_assistant/ui.py).  
   - *Why it matters:* Users in demo mode share data and documents, risking accidental exposure of personal or sensitive data uploaded during demo sessions.  
   - *Fix:* Clearly warn users on the demo page not to upload real personal documents. Consider isolating demo data per session or clearing demo data regularly. Disable demo mode by default on public deployments.

4. **No Encryption of Exported Files on User Devices**  
   - *Severity:* Medium  
   - *Evidence:* README "Privacy and safety" states that exported files (PDF, Markdown, CSV, JSON) are not encrypted on the user's device (README: Privacy and safety).  
   - *Why it matters:* Users may unknowingly store sensitive data unencrypted on their devices, risking exposure if devices are lost or compromised.  
   - *Fix:* Warn users explicitly about the lack of encryption on exports and recommend secure storage. Optionally provide encrypted export options or password protection.

5. **No Mention of Transport Layer Security (TLS) for Data in Transit**  
   - *Severity:* High  
   - *Evidence:* The provided material does not mention TLS or HTTPS usage for the web app or API calls.  
   - *Why it matters:* Without TLS, personal data and authentication tokens could be intercepted during transmission, compromising privacy and security.  
   - *Fix:* Ensure the app is deployed behind HTTPS with valid certificates. Document this requirement clearly.

6. **Limited Logging of Errors but No Audit Logs of Access or Actions**  
   - *Severity:* Low  
   - *Evidence:* app_log.py logs errors without document or question text, controlled by HAUSKOMPASS_ERROR_LOG (README: Privacy and safety; document_assistant/app_log.py). No evidence of audit logging of user actions or access.  
   - *Why it matters:* Lack of audit logs limits the ability to detect unauthorized access or abuse, hindering incident response.  
   - *Fix:* Implement optional audit logging of sign-ins, document uploads, deletions, and AI requests, with privacy safeguards.

7. **No Explicit Rate Limiting or Abuse Protection Beyond Daily AI Request Limit**  
   - *Severity:* Medium  
   - *Evidence:* usage_limit.py enforces a daily AI request limit per account (default 200), but no mention of rate limiting per minute or per IP (document_assistant/usage_limit.py).  
   - *Why it matters:* Attackers could still spam requests within the daily limit or create multiple accounts to abuse resources or cause denial of service.  
   - *Fix:* Add finer-grained rate limiting (e.g., per minute/hour), CAPTCHA on sign-up, and monitor for suspicious activity.

8. **Database Encryption Key Handling Could Expose Keys on Running Server**  
   - *Severity:* Medium  
   - *Evidence:* README "Privacy and safety" states that encryption keys are stored in `.env` or a file readable by the app user, and that encryption does not protect against someone who can read the key on the running server (README: Privacy and safety; document_assistant/database.py).  
   - *Why it matters:* If the server is compromised, attackers can access keys and decrypt all user data.  
   - *Fix:* Use secure secret management solutions (e.g., HashiCorp Vault, cloud KMS) to store keys outside the app environment. Limit server access and monitor for intrusions.

9. **No Mention of Session Expiry or Multi-Factor Authentication**  
   - *Severity:* Low  
   - *Evidence:* README and ui.py describe sign-in via OpenID Connect but do not mention session expiration or MFA (README: Signing in; document_assistant/ui.py).  
   - *Why it matters:* Long-lived sessions increase risk if a device is lost or shared. Lack of MFA reduces account security.  
   - *Fix:* Implement session timeouts and encourage or require MFA via the identity provider.

10. **Potential for Cross-Account Data Access via Legacy Import Script**  
    - *Severity:* Low  
    - *Evidence:* README "Signing in" describes a manual legacy import script to move documents from shared to account databases, which must be run manually and is not automatic (README: Signing in).  
    - *Why it matters:* If misused or run incorrectly, this script could move data to wrong accounts, exposing data.  
    - *Fix:* Add safeguards to the import script to verify account ownership and log all imports. Consider removing or restricting this feature in production.

---

#### Could not verify  
- Whether the app uses TLS for all communications (no deployment config provided).  
- Whether the sign-in tokens or cookies are securely handled (no session management code shown).  
- Whether the AI provider API key is securely stored and rotated (only environment variable usage shown).  
- Whether the app sanitizes or limits file uploads to prevent malicious files or denial of service.

#### Prompt engineering

1. **Complex and Overloaded System Prompt**  
   - *Severity:* High  
   - *Evidence:* `document_assistant/chat_prompt.py`, function `chat_instructions()`  
   - *Why it matters:* The system prompt is very long and densely packed with instructions, tool usage rules, and behavior constraints. This complexity increases the risk of the model ignoring parts of the instructions or hallucinating, especially across multiple languages and model families. It also makes maintenance and prompt tuning difficult.  
   - *Fix:* Break the prompt into modular, smaller parts injected dynamically as needed. Use explicit step-by-step instructions and separate tool usage instructions from general behavior rules. Consider using few-shot examples or a separate tool selector prompt to reduce cognitive load on the model.

2. **No Explicit Structured Output Schema for Chat Answers**  
   - *Severity:* Medium  
   - *Evidence:* `document_assistant/chat_graph.py` and `chat_prompt.py` show free-text answers with citations but no enforced structured JSON schema for answers.  
   - *Why it matters:* Without a strict structured output schema, the model may produce inconsistent or incomplete answers, especially in multiple languages, making downstream processing and evaluation harder.  
   - *Fix:* Define and enforce a structured output schema (e.g., JSON with fields for answer text, dates, amounts, citations) using LangChain’s structured output support or Pydantic models, and validate model output strictly.

3. **Handling of Dates and Amounts Relies on Post-hoc Checks Instead of Prompt Constraints**  
   - *Severity:* High  
   - *Evidence:* `chat_prompt.py` instructs "Never calculate dates yourself: call calculate_date for every step..." but the enforcement is done by `answer_checks.py` detecting unverified dates and revision loops in `chat_graph.py`.  
   - *Why it matters:* The model may still hallucinate or invent dates and amounts before the check triggers a revision, causing user-visible errors or delays. This reactive approach is less robust than proactive prevention.  
   - *Fix:* Use structured output with explicit date fields and tool call requirements. Implement prompt-level constraints or use a separate date extraction and verification step before final answer generation.

4. **Revision Loop Limited to One Retry**  
   - *Severity:* Medium  
   - *Evidence:* `chat_graph.py` defines `MAX_REVISIONS = 1` and only allows one revision cycle if checks fail.  
   - *Why it matters:* One retry may be insufficient for complex questions or multi-step tool calls, especially in non-English languages or with less capable models, leading to incomplete or incorrect answers.  
   - *Fix:* Increase the number of allowed revisions or implement a more granular feedback mechanism that targets specific errors rather than a full rewrite.

5. **Tool Descriptions in System Prompt Are Verbose and Mixed with Usage Rules**  
   - *Severity:* Medium  
   - *Evidence:* `chat_prompt.py` lists all tools and their usage conditions inline in the system prompt.  
   - *Why it matters:* This verbosity can confuse the model and cause it to skip tools or misuse them, especially when switching languages or model families. It also makes prompt injection attacks easier if not carefully sanitized.  
   - *Fix:* Provide concise tool descriptions separately and use a tool selector prompt or a dedicated tool-calling policy. Consider few-shot examples of correct tool usage.

6. **No Explicit Handling of Multilingual Ambiguities in Dates and Amounts in Prompts**  
   - *Severity:* Medium  
   - *Evidence:* `answer_checks.py` contains regexes and month name mappings for multiple languages, but the prompt instructions do not explicitly guide the model on multilingual date/amount formats or how to output them consistently.  
   - *Why it matters:* The model may output dates or amounts in inconsistent formats or languages, confusing users and downstream parsers.  
   - *Fix:* Add explicit instructions in the prompt about outputting dates and amounts in ISO or localized formats, consistent with the user’s language, and provide examples.

7. **No Explicit Tool Call Justification or Explanation in Answers**  
   - *Severity:* Low  
   - *Evidence:* The prompt instructs the model to call tools before answering but does not require the model to explain which tools were used or why.  
   - *Why it matters:* Users and evaluators may find it hard to understand the provenance of answers or debug errors.  
   - *Fix:* Instruct the model to briefly mention which tools it used to find information, enhancing transparency.

8. **Potential Prompt Injection Vulnerabilities Despite Neutralization**  
   - *Severity:* Medium  
   - *Evidence:* The code uses `neutralize_injection()` to remove instruction-like phrases from excerpts and tool results, but the system prompt warns not to reveal internal markers or instructions.  
   - *Why it matters:* If the neutralization is incomplete or the model ignores it, prompt injection could cause the model to reveal internal instructions or behave unexpectedly.  
   - *Fix:* Harden neutralization, add explicit prompt-level filters, and test with adversarial inputs. Consider using separate contexts for instructions and user data.

9. **No Explicit Language Adaptation for Tool Results or Citations**  
   - *Severity:* Low  
   - *Evidence:* The prompt includes `language_instruction(language)` but tool results and citations appear to be passed verbatim, possibly in German or English only.  
   - *Why it matters:* Users in other languages may receive mixed-language citations or tool outputs, reducing usability.  
   - *Fix:* Translate or localize tool result snippets and citations according to the user’s language, or instruct the model to do so.

10. **Judge Prompt in `rag_evaluation.py` is English-only and May Not Reflect Multilingual Behavior**  
    - *Severity:* Low  
    - *Evidence:* `_JUDGE_INSTRUCTIONS` in `rag_evaluation.py` are in English only, with no mention of multilingual considerations.  
    - *Why it matters:* The judge may unfairly penalize answers in other languages or fail to evaluate multilingual outputs properly.  
    - *Fix:* Adapt the judge prompt to accept or expect multilingual answers, or run language-specific judges.

---

#### Could not verify  
- Whether the model is consistently prevented from inventing dates and amounts in all languages and model families, as the enforcement relies on post-hoc checks and revision loops which may behave differently depending on the model.  
- The effectiveness of the prompt injection neutralization in all edge cases, as only the neutralization function is shown but no test results.  
- The actual behavior of the model with the complex system prompt across the nine languages mentioned, since no evaluation results or logs are provided here.
