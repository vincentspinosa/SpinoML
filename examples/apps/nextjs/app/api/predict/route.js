// POST /api/predict: one row or an array of rows, in JSON.
import { SpinoMLError } from "spinoml";
import { trainedModel } from "../../model.js";

export const runtime = "nodejs"; // SpinoML needs Node.js, not the Edge runtime

export async function POST(request) {
  const rows = await request.json().catch(() => null);
  if (!rows) return Response.json({ error: "Send the rows in JSON." }, { status: 400 });
  try {
    const { model } = await trainedModel();
    const output = await model.predict(rows, { metrics: false });
    return Response.json({ predictions: output.predictions, probabilities: output.proba });
  } catch (error) {
    if (error instanceof SpinoMLError) return Response.json({ error: error.message }, { status: 400 });
    throw error;
  }
}
