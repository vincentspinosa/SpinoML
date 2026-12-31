import { Model } from "spinoml";

let loading = null;

export function getModel() {
  loading ??= Model.load("income.json");
  return loading;
}
