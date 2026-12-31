"use client";
import { useState } from "react";

const label = (name) => name.replaceAll("_", " ");

function Field({ column }) {
  const { name, categories, min, max } = column;
  if (categories) {
    return (
      <select name={name}>
        {categories.map((value) => (
          <option key={value}>{value}</option>
        ))}
      </select>
    );
  }
  return (
    <input
      name={name}
      type="number"
      defaultValue={min}
      title={`${min} to ${max}`}
    />
  );
}

export function PersonForm({ columns }) {
  const [result, setResult] = useState(null);

  async function send(event) {
    event.preventDefault();
    const values = Object.fromEntries(new FormData(event.target));
    for (const { name, categories } of columns) {
      if (categories) continue;
      values[name] = values[name] === "" ? null : Number(values[name]);
    }
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify(values),
    });
    setResult(await response.json());
  }

  return (
    <form onSubmit={send}>
      {columns.map((column) => (
        <p key={column.name}>
          <label>
            {label(column.name)} <Field column={column} />
          </label>
        </p>
      ))}
      <button>Predict</button>
      {result?.error && <p role="alert">{result.error}</p>}
      {result?.answer && (
        <p role="status">
          {result.answer} (probability of more than 50K:{" "}
          {(100 * result.probability).toFixed(0)}%)
          {result.unusual && ". This person is unlike those of the training."}
        </p>
      )}
    </form>
  );
}
