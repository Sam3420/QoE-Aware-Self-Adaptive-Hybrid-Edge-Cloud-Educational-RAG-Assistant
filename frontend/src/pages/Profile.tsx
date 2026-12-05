// Learner profile: personalization fields, concept mastery and assessment history.
import { useState, type FormEvent } from "react";
import { api, errorText } from "../api";
import { MasteryPanel } from "../components/mastery";
import { Alert, Badge, Button, Caption, Card, Id, Loading, PageHeader, Table } from "../components/ui";
import { pct, title, when } from "../format";
import { useApp } from "../state";
import type { Assessment, Learner, Options } from "../types";
import { useLoad } from "../useLoad";

/** What each stored field actually changes, per the current source code. */
function UsageNotes() {
  return (
    <Card>
      <h3>How the agent uses these fields</h3>
      <Badge tone="ok">Preferred language</Badge>
      <Caption>
        Read by <code>load_profile</code> and passed to the answer prompt (<code>build_request</code>: 'Answer in …').
      </Caption>
      <Badge tone="warn">Competency level</Badge>
      <Caption>Stored, but a learning session sets competency from the warmup test score instead (beginner if the warmup test is skipped).</Caption>
      <Badge tone="off">Interests and learning preferences</Badge>
      <Caption>Stored in the database only. No assistant or agent code reads them yet.</Caption>
    </Card>
  );
}

function PersonalizationForm({ learner, options }: { learner: Learner; options: Options }) {
  const { learners, flash } = useApp();
  const prefs = learner.learning_preferences;
  const [form, setForm] = useState({
    language: learner.preferred_language ?? "",
    competency: learner.competency_level ?? "",
    interests: learner.interests.join(", "),
    style: prefs.explanation_style ?? "",
    detail: prefs.detail_level ?? "",
  });
  const [error, setError] = useState<string>();
  const [saving, setSaving] = useState(false);
  const field = (name: keyof typeof form) => ({
    value: form[name],
    onChange: (e: { target: { value: string } }) => setForm({ ...form, [name]: e.target.value }),
  });
  const save = async (event: FormEvent) => {
    event.preventDefault();
    setSaving(true);
    setError(undefined);
    try {
      await api.put(`/learners/${learner.id}/personalization`, {
        language: form.language || null,
        competency: form.competency || null,
        interests: form.interests.split(",").map((i) => i.trim()).filter(Boolean),
        explanation_style: form.style,
        detail_level: form.detail,
      });
      learners.reload();
      flash("success", "Personalization saved to the database.");
    } catch (e) {
      setError(errorText(e));
    } finally {
      setSaving(false);
    }
  };
  return (
    <form className="card stack" onSubmit={save}>
      <label className="field">
        <span>Preferred language</span>
        <select {...field("language")}>
          <option value="">Not set (agent uses English)</option>
          {options.languages.map((v) => (
            <option key={v} value={v}>
              {title(v)}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>Competency level</span>
        <select {...field("competency")}>
          <option value="">Not set</option>
          {options.levels.map((v) => (
            <option key={v} value={v}>
              {title(v)}
            </option>
          ))}
        </select>
      </label>
      <label className="field">
        <span>Interests (comma-separated)</span>
        <input {...field("interests")} />
      </label>
      <label className="field">
        <span>Explanation style</span>
        <input {...field("style")} maxLength={500} placeholder="e.g. step-by-step, examples first" />
      </label>
      <label className="field">
        <span>Detail level</span>
        <input {...field("detail")} maxLength={500} placeholder="e.g. brief, detailed" />
      </label>
      {error && <Alert kind="error">{error}</Alert>}
      <Button type="submit" variant="primary" busy={saving}>
        Save to database
      </Button>
    </form>
  );
}

function Body({ learner, options }: { learner: Learner; options: Options }) {
  const assessments = useLoad<Assessment[]>("assessments", () => api.get(`/learners/${learner.id}/assessments`));
  const [chosen, setChosen] = useState<string>();
  const catalogue = options.catalogue.map((t) => t.topic_id);
  // the learner's last-tested catalogue topic first
  const topic = chosen ?? assessments.data?.find((a) => catalogue.includes(a.topic_id))?.topic_id ?? catalogue[0];
  return (
    <>
      <p>
        <strong>{learner.display_name || "Unnamed learner"}</strong> · <Id value={learner.id} /> · created {when(learner.created_at)}
      </p>
      <div className="columns">
        <PersonalizationForm learner={learner} options={options} />
        <UsageNotes />
      </div>
      <h2>Concept mastery</h2>
      {assessments.data && topic ? (
        <>
          <label className="field">
            <span>Topic</span>
            <select value={topic} onChange={(e) => setChosen(e.target.value)}>
              {options.catalogue.map((t) => (
                <option key={t.topic_id} value={t.topic_id}>
                  {t.label}
                </option>
              ))}
            </select>
          </label>
          <MasteryPanel key={topic} learnerId={learner.id} topicId={topic} />
        </>
      ) : (
        <Loading error={assessments.error} />
      )}
      <h2>Assessment history</h2>
      {assessments.data &&
        (assessments.data.length ? (
          <Table
            label="Assessment history"
            rows={assessments.data}
            columns={[
              { key: "created_at", render: (a) => when(a.created_at) },
              { key: "topic_id" },
              { key: "type" },
              { key: "score", render: (a) => pct(a.score) },
              { key: "competency" },
              { key: "session_id" },
            ]}
          />
        ) : (
          <Caption>No warmup or wrapup tests recorded yet.</Caption>
        ))}
    </>
  );
}

export function Profile() {
  const { learner } = useApp();
  const options = useLoad<Options>("options", () => api.get("/options"));
  return (
    <>
      <PageHeader title="Learner profile" kicker="Database · learner_profiles">
        Personalization fields saved with LearningTraceRepository.update_learner_personalization.
      </PageHeader>
      {!learner ? (
        <Alert kind="info">Select or create a learner in the sidebar first.</Alert>
      ) : !options.data ? (
        <Loading error={options.error} />
      ) : (
        <Body learner={learner} options={options.data} />
      )}
    </>
  );
}
