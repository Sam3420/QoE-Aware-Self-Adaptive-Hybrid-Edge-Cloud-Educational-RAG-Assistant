// Multiple-choice questions for the warmup and wrapup tests (scoring happens on the server).
import type { Mcq } from "../types";
import { Caption } from "./ui";

export const LETTERS = "ABCD";

export function Choices({
  name,
  options,
  value,
  onChange,
  disabled,
}: {
  name: string;
  options: string[];
  value: number | null;
  onChange: (index: number) => void;
  disabled?: boolean;
}) {
  return (
    <>
      {options.map((option, i) => (
        <label key={i} className="choice">
          <input type="radio" name={name} checked={value === i} disabled={disabled} onChange={() => onChange(i)} />
          <span>
            {LETTERS[i]}. {option}
          </span>
        </label>
      ))}
    </>
  );
}

export function McqList({
  items,
  answers,
  onChange,
  disabled,
}: {
  items: Mcq[];
  answers: (number | null)[];
  onChange: (answers: (number | null)[]) => void;
  disabled?: boolean;
}) {
  return (
    <>
      {items.map((item, n) => (
        <fieldset key={item.question_no} className="card question">
          <legend>
            Q{item.question_no}. {item.question}
          </legend>
          <Caption>
            Concept: {item.concept || "—"}
            {item.reason ? ` · ${item.reason}` : ""}
          </Caption>
          <Choices
            name={`q${item.question_no}`}
            options={item.options}
            value={answers[n] ?? null}
            disabled={disabled}
            onChange={(choice) => onChange(items.map((_, i) => (i === n ? choice : (answers[i] ?? null))))}
          />
        </fieldset>
      ))}
    </>
  );
}
