/**
 * The files that the examples of the Documentation read: fictional, the same at each run, one content
 * for one name. They draw the pictures of the chart pages (`npm run docs:charts`), and the test
 * `package/tests/docs-run.test.ts` runs every example on them.
 */

/** Numbers that look random and are the same at each run. */
function generator(seed: number) {
  let state = seed;
  const random = () => {
    state = (state * 1103515245 + 12345) % 2147483648;
    return state / 2147483648;
  };
  const normal = () => Math.sqrt(-2 * Math.log(1 - random())) * Math.cos(2 * Math.PI * random());
  const pick = <T>(list: readonly T[], power = 1): T => list[Math.floor(random() ** power * list.length)]!;
  return { random, normal, pick };
}

const day = (from: string, days: number) => new Date(Date.parse(from) + days * 86_400_000).toISOString().slice(0, 10);
const csv = (lines: unknown[][], separator = ",") =>
  `${lines.map((l) => l.map((v) => (new RegExp(`["${separator}\n]`).test(String(v)) ? `"${String(v).replaceAll('"', '""')}"` : v)).join(separator)).join("\n")}\n`;

const CITIES = ["Paris", "Lyon", "Marseille", "Lille", "Nantes", "Bordeaux", "Nice", "Rennes"];
const POST_CODES = ["75011", "69003", "13006", "59000", "44000", "33000", "06000", "35000"];
const PLANS = [
  { plan: "basic", visits: 8, purchases: 5 },
  { plan: "family", visits: 20, purchases: 17 },
  { plan: "premium", visits: 32, purchases: 13 },
];
const OPINIONS = ["arrived late, I want a refund!", "was perfect, thank you", "is still missing", "came in the wrong size", "was easy, I will come back!", "cost more than expected"];
const CUSTOMER = ["customer_id", "age", "income", "city", "plan", "visits", "purchases", "spending", "zip_code", "email", "phone", "referral", "comment", "signup_date", "last_visit", "churned"];

function customers(n: number, firstId: number, seed: number): unknown[][] {
  const { random, normal, pick } = generator(seed);
  const other = generator(seed + 100);
  return Array.from({ length: n }, (_, i) => {
    const p = PLANS[Math.min(2, Math.floor(random() * 3))]!;
    const age = Math.round(Math.min(80, Math.max(18, 44 + 13 * normal())));
    const income = Math.round(Math.exp(10.4 + 0.012 * (age - 44) + 0.42 * normal()));
    const visits = Math.max(0, Math.round((p.visits + 3.4 * normal()) * 10) / 10);
    const purchases = Math.max(0, Math.round((p.purchases + 2.4 * normal()) * 10) / 10);
    const spending = Math.max(5, Math.round((30 + 9 * purchases + 2.2 * visits + 0.8 * (age - 44) + 24 * normal()) * 100) / 100);
    const churned = random() < 1 / (1 + Math.exp(-(1.6 - 0.16 * purchases - 0.03 * (age - 44)))) ? "yes" : "no";
    const city = pick(CITIES, 1.6);
    const phone = random() < 0.22 ? "" : `06 ${String(Math.floor(random() * 1e8)).padStart(8, "0").replace(/(\d\d)(?=\d)/g, "$1 ")}`;
    const referral = random() < 0.61 ? "" : `C${1000 + Math.floor(random() * 600)}`;
    const signup = Math.floor(other.random() * 1200);
    return [
      `C${firstId + i}`, age, income, city, p.plan, visits, purchases, spending,
      POST_CODES[CITIES.indexOf(city)], `client${firstId + i}@${other.pick(["mail.com", "post.fr", "box.org"])}`, phone, referral,
      `Order ${10_000 + Math.floor(other.random() * 90_000)} ${other.pick(OPINIONS)}`,
      day("2023-01-02", signup), day("2023-01-02", signup + 1 + Math.floor(other.random() * (1270 - signup))), churned,
    ];
  });
}

/** Each file by its name. */
export function exampleFiles(): Record<string, string> {
  const all = customers(600, 1000, 7);
  const { random, normal, pick } = generator(11);
  const sales = Array.from({ length: 120 }, (_, d) => {
    const value = Math.round((420 + 1.8 * d) * [0.8, 0.85, 0.9, 1, 1.25, 1.5, 0.7][d % 7]! + 25 * normal());
    return [day("2026-01-05", d), value, Math.round(value / 4.2 + 6 * normal())];
  });
  const daily = Array.from({ length: 177 }, (_, d) => [day("2026-01-05", d), Math.round((300 + 0.9 * d) * [0.8, 0.85, 0.9, 1, 1.25, 1.5, 0.7][d % 7]! + 15 * normal())]);
  const orders = Array.from({ length: 900 }, (_, i) => [`O${5000 + i}`, `C${1000 + Math.floor(random() * 600)}`, Math.round(1000 + 9000 * random()) / 100, day("2026-01-05", Math.floor(random() * 170))]);
  const houses = Array.from({ length: 300 }, () => {
    const [surface, rooms, age, distance] = [Math.round(30 + 120 * random()), 1 + Math.floor(random() * 6), Math.floor(random() * 90), Math.round(random() * 250) / 10];
    return [surface, rooms, age, distance, Math.round(40_000 + 3100 * surface + 6000 * rooms - 500 * age - 2500 * distance + 15_000 * normal())];
  });
  // Rows of different lengths, two units, dates written the American way, several words for true and false.
  const messy = Array.from({ length: 60 }, (_, i) => {
    const row = [`C${3000 + i}`, 20 + (i % 50), i % 3 ? `${55 + (i % 40)} kg` : `${120 + (i % 80)} lb`, `${String(1 + (i % 12)).padStart(2, "0")}/${String(1 + (i % 28)).padStart(2, "0")}/2026`, pick(["Yes", "no"]), pick(CITIES)];
    return i === 12 ? [...row, "extra"] : i === 30 ? row.slice(0, 4) : row;
  });
  return {
    "customers.csv": csv([CUSTOMER, ...all]),
    "customers.tsv": csv([CUSTOMER, ...all], "\t"),
    "train.csv": csv([CUSTOMER, ...all.slice(0, 480)]),
    "test.csv": csv([CUSTOMER, ...all.slice(480)]),
    "customers_2027.csv": csv([CUSTOMER, ...customers(400, 7000, 19)]),
    "new_customers.csv": csv([CUSTOMER, ...customers(120, 9000, 23)].map((l) => l.slice(0, -1))),
    "messy_customers.csv": csv([["customer_id", "age", "weight", "signup_date", "subscribed", "city"], ...messy]),
    "orders.csv": csv([["order_id", "customer_id", "amount", "ordered_on"], ...orders]),
    "sales.csv": csv([["day", "sales", "orders"], ...sales]),
    "daily_sales.csv": csv([["day", "sales"], ...daily]),
    "houses.csv": csv([["surface", "rooms", "age", "distance", "price"], ...houses]),
  };
}
