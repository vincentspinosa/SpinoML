/** Ordinary and strange files, for the tests of the memory: whatever the way they are kept, the data must be the same. */
export function memoryFiles(): Record<string, string> {
  let s = 7;
  const r = () => (s = (s * 48271) % 2147483647) / 2147483647;
  const two = (v: number) => String(v).padStart(2, "0");
  const day = () => `202${Math.floor(r() * 5)}-${two(1 + Math.floor(r() * 12))}-${two(1 + Math.floor(r() * 28))}`;
  const csv = (names: string, rows: number, row: (i: number) => unknown[]) => `${[names, ...Array.from({ length: rows }, (_, i) => row(i).join(","))].join("\n")}\n`;
  return {
    "mixed.csv": csv("price,gap,user,age,city,paid,day,when,note", 3000, (i) => [(r() * 1000).toFixed(3), r() < 0.1 ? "" : (r() * 1000).toFixed(3), Math.floor(r() * 9e8), Math.floor(r() * 90), ["Paris", "Lyon", "Saint-Etienne-du-Rouvray"][Math.floor(r() * 3)], r() > 0.5 ? "yes" : "no", day(), `${day()}T${two(Math.floor(r() * 24))}:30:00`, `a comment with the number ${i}`]),
    "numbers.csv": "a,b,c,d\n-0,0.5,9007199254740993,1e308\n0,-0,9007199254740992,-1e308\n-0.0,0.1,-9223372036854775808,5e-324\n1.50,Infinity,9223372036854775807,0.30000000000000004\n",
    "texts.csv": 'name,quoted\n"Hélène","a ""quote"", a comma"\n"日本語のとても長いテキスト","two\nlines"\n"👩‍🔬 the scientist","back\\slash"\nNA,""\n"Hélène","a ""quote"", a comma"\n',
    "missing.csv": "one,all,none,text,when\n1,,1,,2024-03-01T10:00:00.900\n,,2,b,2024-03-01T10:00:00+02:00\n3,,3,NA,\n",
    "one-row.csv": "x,y\n1,a\n",
    // More different values than the ones that are shared (65,536), then the first ones again.
    "different.csv": csv("id,text", 70_000, (i) => [i % 68_000, `value ${i % 68_000}`]),
  };
}

/** `rows` rows with a column of each ordinary type. */
export function mixedCsv(rows: number): string {
  let s = 7;
  const r = () => (s = (s * 48271) % 2147483647) / 2147483647;
  const two = (v: number) => String(v).padStart(2, "0");
  const lines = ["price,size,ratio,gap,user,age,city,paid,day,score"];
  for (let i = 0; i < rows; i++) {
    lines.push([(r() * 1000).toFixed(3), (r() * 1000).toFixed(3), (r() * 1000).toFixed(3), r() < 0.1 ? "" : (r() * 1000).toFixed(3), Math.floor(r() * 9e8), Math.floor(r() * 90), ["Paris", "Lyon", "Marseille", "Saint-Etienne-du-Rouvray", "Brest"][Math.floor(r() * 5)], r() > 0.5 ? "yes" : "no", `202${Math.floor(r() * 5)}-${two(1 + Math.floor(r() * 12))}-${two(1 + Math.floor(r() * 28))}`, (r() * 1000).toFixed(3)].join(","));
  }
  return `${lines.join("\n")}\n`;
}
