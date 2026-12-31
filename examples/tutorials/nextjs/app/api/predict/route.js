import { SpinoMLError } from "spinoml";
import { getModel } from "../../model.js";

export const runtime = "nodejs";

export async function POST(request) {
  const person = await request.json().catch(() => null);
  if (!person || Array.isArray(person)) {
    return Response.json({ error: "Send one person." }, { status: 400 });
  }
  try {
    const model = await getModel();
    const output = await model.predict(person, { threshold: 0.3 });
    const column = output.classLabels.indexOf(">50K");
    return Response.json({
      answer: output.predictions[0],
      probability: output.proba[0][column],
      unusual: output.extrapolation.flagged[0],
    });
  } catch (error) {
    if (!(error instanceof SpinoMLError)) throw error;
    return Response.json({ error: error.message }, { status: 400 });
  }
}
