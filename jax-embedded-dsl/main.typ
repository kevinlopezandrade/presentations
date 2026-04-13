#import "@preview/typslides:1.3.0": *

// Project configuration
#show: typslides.with(
  ratio: "16-9",
  theme: "bluey",
  // font: "CMU Sans Serif",
  font-size: 20pt,
  link-style: "color",
  show-progress: true,
)

// The front slide is the first slide of your presentation
#front-slide(
  title: "JAX Frontend in Rust !?",
  subtitle: [A Dive into Embedded DSLs],
)

#focus-slide[
  FIRST STEP: LEARN RUST !
  #align(center)[
    #image("images/rust.png", width: 70%)
  ]
]

// Custom outline
// #table-of-contents()

// Title slides create new sections
#title-slide[
  What is JAX
]

#slide(title: "What is JAX")[
  Functional Programming in Numpy
  #align(center)[
    #image("images/whats-jax.png", width: 100%)
  ]
  mattjj: One of the core authors of JAX
]

#focus-slide[
   WTF IS A UNTYPED TAGFUL FINAL INTERPRETER !
]

#slide(title: "DSL: Untyped Tagful Initial in Rust")[
  #set text(size: 15pt)
  DSL allows nonsense i.e add(2, True). No Compile-Time Safety !.

  #stress("Untyped"): Use a universal type (Python Style).
      ```rust
enum Expr {
    Lit(i32),
    Neg(Box<Expr>),
    Add(Box<Expr>, Box<Expr>),
}

impl Expr {
    fn lit(i: i32) -> Expr {
        Expr::Lit(i)
    }

    fn neg(r: Expr) -> Expr {
        Expr::Neg(Box::new(r))
    .
    .
    .
}

      ```
  The nonsense will always be catched at runtime for both Python and Rust.
]

#slide(title: "Interpreters")[
  #set text(size: 16pt)
Pattern matching! i.e You build an AST and then pass it to an interpreter.
  #reddy("Loses benefits of the Rust compiler.")
  ```rust
fn eval(&self) -> i32 {
    match self {
        Expr::Lit(i) => *i,
        Expr::Neg(r) => -r.eval(),
        Expr::Add(r1, r2) => r1.eval() + r2.eval(),
    }
}

// We can also pretty-print expressions:
fn view(&self) -> String {
    match self {
        Expr::Lit(i) => i.to_string(),
        Expr::Neg(r) => format!("(-{})", r.view()),
        Expr::Add(r1, r2) => format!("({} + {})", r1.view(), r2.view()),
    }
}

  ```
// This style is called #stress("Untyped Tagful Initial in the literature").
]

#slide(title: "Extensionability Problem")[
  #cols(columsn: (1fr, 1fr))[
  - What if we want to add more interpreters ? #greeny("All good, just code another interpreter.")
  - What if we want to add more expressions ? ```rust
  enum Expr {
      Lit(i32),
      Neg(Box<Expr>),
      Add(Box<Expr>, Box<Expr>),
      Mul(Box<Expr>, Box<Expr>),
  }
    ```
#reddy("WE HAVE TO CHANGE ALL THE PREVIOUS INTERPRETERS") since pattern matching. Rust will not compile.
  ][
  #align(center)[
    #image("images/scared.png", width: 60%)
  ]
  ]
]

#focus-slide[
  TYPED TAGLESS FINAL Interpreters to the rescue.
]

#slide(title: "WTF is Typed Tagless Final: General Abstract Nonsense")[
  // WTF is Typed Tagless Final
  $x ~ P( dot.op | "How can I introduce typed tagless final ? At least the idea")$
  #framed(title: "From Gemini")[
    To introduce Typed Tagless Final in your presentation, you need to #reddy("pivot") from
    "Data" (Enums) to "Behavior" (Traits). The core idea is that instead of
    building a tree (Initial style), you define a Language Interface. Your
    "expressions" become generic calls to a trait, and your "interpreters" become
    concrete implementations of that trait.
  ]
  #place(bottom + right, dx: 0.5cm, dy: 0.5cm)[
    #image("images/scared-crux.png", width: 25%)
  ]
  Paper that the JAX authors refer to in the github issue.
]

#slide(title: "Traits and Generic Associated Types")[
More simple:
  #framed("A DSL program is now a generic function. The interpreter is a 'trait' that your DSL is applied to. i.e DSLProgram(Trait).
  
Composition is achieved by stacking implementations of the trait. VMAP{VJP{EVAL}}
")

  For this to work in Rust we need to use #reddy("Generic Associated Types").

  #stress("From Rust Docs"): "As the name suggests, generic associated types are an extension that permit
  associated types to have generic parameters."
]



#focus-slide[
  ARE THERE BENEFITS ? YES!. Nonsense will not compile. Solves the Extensionability Problem.
]

#slide(title: "Typed Tagless Final: Expr<T>")[
#set text(size: 14pt)
At the price of verbosity.

Think of an expression as producing a value of some type `T`.
The interpreter decides what “a value of type T” *means*.
```rust
use ndarray::{ArrayD};

trait Tracer {
  type Expr<T>;
  fn lit(x: ArrayD<f32>) -> Self::Expr<ArrayD<f32>>;
  fn add(x: &Self::Expr<ArrayD<f32>>, y: &Self::Expr<ArrayD<f32>>) -> Self::Expr<ArrayD<f32>>;
}

struct Eval;
impl Tracer for Eval {
  type Expr<T> = T;

  fn lit(x: ArrayD<f32>) -> Self::Expr<ArrayD<f32>> {
     x 
  }

  fn add(x: &Self::Expr<ArrayD<f32>>, y: &Self::Expr<ArrayD<f32>>) -> Self::Expr<ArrayD<f32>> {
      x + y
  }
}

```
]

#slide(title: "More Benefits")[
  #set text(size: 16pt)
  #stress("Because of Monomorphization"): Rust generates a specialized version of your function for every interpreter.
  At Runtime: All the "trait machinery" and "type checking" disappears. You are left with raw machine code.

  #stress("No Tags"): There are no match arms to check. The CPU just does the math.

  Lets compute the follwoing simple polynomial to check:
  $
    F_B (x)= sum_(b=0)^(B-1) g_b (x) "where" 
    g_b (x)= 2(x+7b+1)(x+7b+2)-(x+7b+3)(x+7b+4)+(x+7b+5).
  $
  #align(center)[
    #image("images/bench.png", width: 75%)
  ]

  // #align(center)[
  //   #framed[
  //   #set text(size: 12pt)
  //   ```
  //       case   blocks    nodes    iters         result      build  initial ns/op compiled ns/op   speedup
  //  poly-16       16      367  1000000          73256   14.208µs         820.13          15.91     51.55x
  //  poly-64       64     1471   300000        4382368   41.416µs        3187.85          92.45     34.48x
  // poly-256      256     5887    80000      275634816   80.375µs       13417.68         452.11     29.68x
  //   ```
  // ]
  // ]
]

#slide(title: "Reality Check. JAX Frontend in Rust !?")[
  - If one ones wants high order functions also as expressions it becomes even more complicated and verbose. For a clean interface one need to resort to macros.

  - Writing a fully JAX Frontend in Untyped Tagful Final in Rust is doable.
    Tagful will be the universal type we introduced before and well make our dsl trait to express the operations with that universal type as the operand.

  - Typed Tagless Final is way harder, but with enough motivation and sacrificing a cleaner api and using macros is doable as well.

  - At the end everying will lower to MLIR from a JaxExpr so performance should be equal.
]

// // Columns
// #slide(title: "Columns")[
//
//   #cols(columns: (2fr, 1fr, 2fr), gutter: 2em)[
//     #grayed[Columns can be included using `#cols[...][...]`]
//   ][
//     #grayed[And this is]
//   ][
//     #grayed[an example.]
//   ]
//
//   - Custom spacing: `#cols(columns: (2fr, 1fr, 2fr), gutter: 2em)[...]`
//
//   - Sample references: @typst, @typslides.
//     - Add a #stress[bibliography slide]...
//
//     1. `#let bib = bibliography("you_bibliography_file.bib")`
//     2. `#bibliography-slide(bib)`
// ]
//
// // Bibliography
// #let bib = bibliography("bibliography.bib")
// #bibliography-slide(bib)
