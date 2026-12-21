 import Anthropic from "@anthropic-ai/sdk";

  const client = new Anthropic();

  const res = await client.messages.create({
    model: "claude-opus-5-5",
    max_tokens: 1024,
    output_config: { effort: "low" },
    system: "Responda em português, em no máximo 3 frases.",
    messages: [{ role: "user", content: "O que é um token em um LLM?" }],
  });

  if (res.stop_reason === "refusal") throw new Error("recusado");
  for (const b of res.content) if (b.type === "text") console.log(b.text);

  const { input_tokens, output_tokens } = res.usage;
  const custoUSD = (input_tokens * 4 + output_tokens * 20) / 1_000_000; // Opus 5.5: $4/$20 por 1M
  console.log({ input_tokens, output_tokens, custoUSD, stop: res.stop_reason });
