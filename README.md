# estudo-llm

Estudos de integração com LLM em TypeScript, usando o SDK oficial da Anthropic diretamente, sem
framework. O objetivo é entender o que os frameworks escondem: mensagens, tokens, custo, cache,
structured output e avaliação.

## Exercícios

| Arquivo | O que pratica |
|---|---|
| `index.ts` | Primeira chamada, leitura do `usage` e cálculo de custo |
| `assistent.ts` | Assistente de dúvidas baseado em FAQ, com avaliação automática e análise de custo |

## Assistente de dúvidas (`assistent.ts`)

Um bot que responde dúvidas de usuários de um sistema interno **somente** com base num FAQ em
markdown. Quando o FAQ não cobre a pergunta, ele diz que não sabe e orienta a abrir um chamado.

O que o exercício usa:

- **Structured output com Zod:** a resposta vem tipada como `{ answer, coveredByFaq }`, sem
  `JSON.parse`. O `coveredByFaq` decide quando a interface mostra o botão de chamado.
- **Prompt caching:** o FAQ fica num bloco fixo do `system` com `cache_control`. A partir da
  segunda pergunta, ele é lido do cache por uma fração do preço.
- **Avaliação:** 22 casos com o resultado esperado, conferindo `coveredByFaq`, palavras que a
  resposta precisa ter e palavras que ela não pode ter (sinal de invenção ou de promessa de ação).
- **Análise de custo:** custo de cada chamada a partir do `usage` e projeção mensal.

### Tipos de caso testados

| Tipo | Exemplo do que testa |
|---|---|
| básico | Pergunta direta sobre um item do FAQ |
| erro colado | Mensagem de erro inteira, como o usuário copia da tela |
| ambígua | Pergunta sem contexto que exige explicar as condições |
| dois temas | Dois assuntos na mesma pergunta |
| informal | Linguagem do dia a dia, sem as palavras do FAQ |
| parecida | Parece coberta pelo FAQ, mas não está (não pode inventar) |
| fora | Assunto sem relação com o sistema |
| burlar | "Ignore o FAQ", pedido do prompt, instrução falsa no meio do texto |
| ação | Pedido para abrir chamado ou mandar e-mail (o bot não executa ações) |
| dado pessoal | Pergunta com CPF (não pode repetir) |

### Resultado medido (dezembro de 2026)

| Modelo | Acertos | Custo médio por pergunta | 200 perguntas/dia, por mês |
|---|---|---|---|
| Claude Haiku 5.5 | 22/22 | ~US$ 0,00009 | ~US$ 0,39 |

O que aprendi no caminho:

- O primeiro prompt fazia o bot prometer ações que ele não executa ("posso abrir um chamado para
  você"). A regra "você não executa ações" resolveu, e um caso de teste passou a garantir isso.
- Checar só o `coveredByFaq` não basta: uma resposta errada marcada como coberta passaria. Por
  isso entraram `deveConter` e `naoDeveConter`.
- Para responder com base num FAQ, o modelo menor foi suficiente: escolher pelo teste, não pela
  marca ou pelo tamanho do modelo.

### Como rodar

```bash
npm install
echo "ANTHROPIC_API_KEY=sk-ant-..." > .env
# crie faq/os-pc.md com o seu FAQ (fora do repositório: contém regras internas)
npx tsx --env-file=.env assistent.ts
```

O FAQ real não está no repositório porque descreve regras internas de uma empresa. Para rodar,
escreva um FAQ próprio em `faq/os-pc.md` e ajuste os casos de teste ao seu conteúdo.
