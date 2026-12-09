# Projekt LINALG SF1672

Grupp: Linear Programming 2 
- Karl Alexander Oddshammar
- Victor Colton Oddshammar
- Jakob Bergström
- Carl Kjellberg
- Rasums Willén
- Axel Ahldin


## Summary
We have constructed a linear classifier that classifies handwritten images (0 vs 1s) from the [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) dataset. 

### Method
We used two methods, the centroid method as a control method and one method that uses a linear-programming
approach. All desired results can be found here: 

- [Project presentation](SF1672%20Grupp%202%20LP%20Presentation.pdf)
- [Summary Results](results.json)
- [Data Files](src/linear_classifier/data)
- [Output Weights](src/linear_classifier/output)

In short, the MNIST dataset contains(ed) 14,780 images of 0s, and 1s, with about the same number of both classes.
We divided it into 11,000 training images to train the models on and used 3,780 for validation. The split was made
using a random permutation of the array indices.

Each image in MNIST is 28x28 in grayscale, so only one value per pixel indicating the intensity of said pixel (0 = black),
(1 = white). We flattened each image into a (784, ) vector. We then relabeled the 0s to have label -1 and the ones to have
label 1. 

#### The centroid method
The naive approach, construct the mean vectors of the classes, $\bar{v}, \bar{u}$ 0 and 1 respectively, and 
let $w = \bar{v} - \bar{u}$ be the normal vector. Our hyperplane is thus $H = \{x: w^Tx = 0\}$. We want the hyperplane to cut through the midpoint
between the mean vectors, $m = \frac{1}{2}(\bar{u} + \bar{v})$. Introduce a bias term to allow the plane to shift
then solve $w^Tm + b = 0 \iff b = -w^Tm$. 

Our final hyperplane is $H = \{x: w^Tx + b = 0\}$ and we are essentially done. Our classification rule becomes 
$\hat{y} = \operatorname{sign}(w^Tx + b)$. In the incredibly improbable scenario that the expression is 0
then the result is undefined, then the class  is as a default classified as a 1.  

Quick note on why the classification rule works, the class whose mean is $\bar{v}$ gets the positive side, reason
being $w^T\bar{v} = w^T(\bar{v} - m) = w^T\frac{1}{2}(\bar{v} - \bar{u}) = \frac{1}{2}||w||^2 > 0$ and vice versa.

The result for this control method was 27/3780 errors on validation data.

#### The LP method
The problem with the centroid method is that it only uses two points of the data, on a harder example where the 
*clouds* of the different classes are streched along a direction that is not $\bar{v} - \bar{u}$ it would perform
terribly. I would recommend consulting slide 4.

Thus we instead use a linear program. We reshape our problem into the standard form:

$$\operatorname{min}_{w, b, \xi} \sum_{i=1}^N \xi_i + \gamma ||w||_1$$

Subject to:

$$y_i(w^Tx_i + b) \ge 1 - \xi_i, \quad \xi_i \ge 0, \quad i = 1,\dots, N$$

There are numerous ways to solve said system, we will use an algorithm called simplex which is first introduced
when needed, right now we focus on the important mathematics behind the general problem. From now on, I will sometimes refer to $w^Tx + b$ as $f(x)$ to save some burden. I will refer to 
$H = \{x: f(x) = 0\}$ as the "decision boundary". I will use the term image/vector/data point interchangably.
I will often refer to the sum we are minimizing as the "objective". Furthermore, i often refer to the coordinates
of $w$ as "weights" since that is established lingo.

##### General Model:
- **The general idea**: The idea is to create constraints that say that every point is correctly classified. 
Those constraints would be $y_i = \operatorname{sign}(f(x_i))$ which can be rewritten into $y_i f(x_i) > 0$
since remember $y_i = \pm 1$ and labels are ${\-1, 1}$ for 0s vs 1s respectively, that setup means correctly
classified 0s should be on the side of the decision boundary where $f(x) < 0$ and vice versa. 

- **Why $\ge 1$ and not $> 0$ and how does this affect the model?** A strict inequality cannot be optimized
over and $\ge 0$ allows $(w, b) = 0$ as an optimal solution. The hyperplane however is invariant under scaling. 
Say we used $w^Tx + b = 1$, then using $\lambda (w, b)$ means that $\lambda w^Tx + \lambda b = \lambda$ has
the same solution set. Choosing exactly 1 and not any other arbitrary RHS has a few convenient properties which
will become clear later.

- **The slack variables** $\xi_i$ measures how wrong the model is on image
i, or on other words how much we are violating constraint i. If $\xi_i \ge 1$ we can see that the RHS of constraint
i has the incorrect sign and thus that image is misclassified. This is needed because the data will not be perfectly 
linearly separable (and we need something to minimize, see below). 

- **The $\gamma ||w||_1$ term**: This usage is called L1-Lasso and is commonly used for feature selection. 
$\gamma$ is a hyperparameter choosen on the validation set. $||w||_1$ is the L1 norm (search it up online). 
In short, penalizing a large L1-norm means that the margin measured in the $L_{\infty}$ norm. What the
margin is and the consequences are discussed more in detail below. The general result is that it penalizes
large weights, specifically penalizing the L1 norm causes a lot of weights to go to 0 resulting in a sparse
representation. I recommend consulting the presentation slide 13 for a solid visual. 

- **What to minimize?** We cannot directly minimize the no. of errors directly, there is no clean linear way
to do so, we could have an algo that checks solutions to find the best ones but then a) it would have nothing to do 
with LP which is what the assignment is about, b) that's generally speaking NP-hard and unfeasible anyways. Therefore,
we minimize the sum of the slack-variables (the $\xi$ terms). This is an upper-bound on the total number of errors
since $\xi_i \ge 1$ means a misclassified image. So $\sum \xi_i = \text{max \# of errors}$.

####The Margin, definition and math
A logical question to ask is, besides the sign what does the size of $f(x)$ indicate? For example does $f(x_1) = 10$
mean that the model is more sure about the classification of $x_1$ vs $x_2$ if $f(x_2) = 5$? Not really, consider
$w^Tx = ||w||_2 ||x||_2 \operatorname{Cos}(\theta)$. 

What one would actually care about is the distance between the decision boundary H and the vector, in general,
the model could be said to be more "condifent" about the classification of a vector with a longer distance from H.
To find the distance between a data point $x$ and the boundary, project $x$ onto $H$. Using the standard formula
for the orthogonal projection (note we shift with $p \in H$ since H is unlikely to be a subspace) we have:

$$z = \frac{(x-p) \cdot w}{||w||^2}w, \quad z \perp H$$

Now we have: $(x-p) \cdot w = w^Tx + b = f(x)$ so $z = \frac{f(x)}{||w||^2}w$ and the distance becomes
$||z|| = \frac{|f(x)|}{||w||_2}$. An important result is that scaling $(w, b)$ has the same effect on
the numerator and denominator and the distance is unchanged. 

With this in mind, lets consider *margin*. Assume at first the data is perfectly linearly separable, then 
$y_i f(x_i) = |f(x_i)|$ for all i. We define the margin as the distance between the image and the decision boundary H,

$$\text{margin} = \operatorname{min}_i \operatorname{dist}(x_i, H) = \operatorname{min}_i |f(x_i)| / ||w||_2$$

Now **important**! This is where it all connects with the scaling argument above, the constant in the RHS of
the constraints $y_i f(x_i) \ge 1 \iff |f(x_i)| \ge 1$ will control what the denominator is at the optimum. 
Why? If every image was correctly classified and for each constraint we had strictly $|f(x_i)| > 1$ then it
follows that the optimizer could lower $(w, b)$ whilst still classifying all images correctly and thus that 
cannot be an optimum. Therefore, at the optimum we have the equality $|f(x_i)| = 1$ which means that the margin
is $1/||w||_2$. 

This is why most SVMs seek to minimize the L2 norm, it results in a larger margin. I recommend consulting slide
6 to see why that is a desirable trait. The hypothesis is that the model will generalize better/perform better
on unseen datapoints.

Now the issue at hand, we cannot minimize the L2 norm because it is not linear. More specifically, to solve the
optimization problem using an LP setup, we need every partial derivative of the objective with regards to a variable
to be constant. The coordinates in $w$ are separate variables, trying to differentiate if we used the $||w||_2$ term results
in:

$$\frac{\partial w_i}{\partial O} = \text{impact on $\xi$ terms} + 2\gamma w_i$$

**Note**, as we will later see changing a variable is likely to impact the $\xi$ terms thus that effect is 
included in the derivative, I have excluded the math behind it for now for brevity, it will become clear later
what is going on when we dicuss simplex.

To solve this issue we replace it with the L1 norm. First more importantly, we discuss what the practical results are behind this,
then we go on a cultural excursion to explain the connection to the max-norm. 

**What changes?** As shown using L2, the derivative is $2\gamma w_i$, the closer $w_i$ gets to 0 the smaller the derivative,
this means that the effect on the objective becomes smaller and smaller as we approach 0, 
the optimizer gains practically nothing from reducing $w_i = 0.01$ to $0.001$, the result is that weights almost never
become 0. 

Using L1, the derivative is $\gamma \operatorname{sign}(w_i)$. Why? because $||w||_1 = \sum |w_i|$ so
changing $w_i$ in the same direction as its current sign increases the norm but changing it in the opposite 
direction reduces it. The important bit is that the effect on the objective is constant $\gamma$ no matter how
small $w_i$ is. Some explanations online will talk about the diamond vs the ball that forms the solution region
when discussing L1, vs L2, in our case that picture is a bit messy because the problem does not simply live in $R^{784}$.

In our case, the usage of a fully linear model and simplex means the feasible region is already a polyhedron with
the optimum at vertices where a lot of variables are naturally 0 which is another contributor to the sparse $w$.
I recommend consulting slide 13. 

**But our data is not linearly separable?** This means the above definition of margin doesnt work because some
images will be on the incorrect side of the hyperplane. We instead define the margin as $1/||w||_1$ and images
are allowed to go inside the margin or even cross the hyperplane, this error is measured by the $\xi_i$ terms. 
The margin can be visualized as the hyperplanes $w^Tx + b \pm 1$. See slide 7.

$1/||w||_1$ is no longer the Euclidean distance between a point on the plane(s) $w^Tx + b = \pm 1$ and $H$, instead
it can be shown that the expression is equal to the distance between a point on those same planes measured in 
the max-norm. This is derived at an extra section at the end as to keep this relatively brief. 

We have that: $y_i f(x_i) \ge 1 - \xi_i$ and if an image is misclassified the RHS < 0 so:
- $\xi_i = 0$: The point is outside the margin on the correct side
- $0 < \xi_i < 1$: The point is inside the margin, still on the correct side
- $\xi_i > 1$: The point is on the wrong side

Brief reminder for why this is true, the distance now in the max-norm is $|f(x)|/||w||_1$ so for all images
with $|f(x_i)| > 1$ they will be greater distance from H than the points on the margin planes. Another way to see it,
if $y_i f(x_i) = k$ then increasing $k$ pushes the plane outwards. 

I recommend rereading this section a couple of times before continuing. 

#### Optimizer Summary
Now we have a good grasp of the problem, the optimizer minimizes the upper bound on errors and the L1 norm term
maximizes the margin. The $\gamma$ parameter can be seen as what relative importance we want to place on
$\sum \xi_i$ vs $||w||_1$, that is, the relative importance of minimizing the upper bound vs maximizing the 
margin. 

Here I aim to consider the precise effect of modifying $\gamma$. First what we can actually prove:

**Informal Theorem** : Let $w^*$, $N(\gamma) = ||w^*||_1$ $E(\gamma) = \sum \xi_i^*$ be the optimum values for a given $\gamma$. As $\gamma$
increases $||w^*||_1$ can only decrease (so the margin increases) and the total slack can only increase. 

"PROOF": Take $\gamma_1 < \gamma_2$, with optima $(N_1, E_1)$ and $(N_2, E_2)$. Each optimum is at least as
good as the other optimum under its own $\gamma$, we get:

- $E_1 + \gamma_1 N_1 \le E_2 + \gamma_1 N_2$ (optimal at $\gamma_1$)
- $E_2 + \gamma_2 N_2 \le E_1 + \gamma_2 N_1$ (optimal at $\gamma_2$)

Now add the two inequalities, the $E$ terms will cancel:

$$\gamma_1 R_1 + \gamma_2 R_2 \le \gamma_1 R_2 + \gamma_2 R_1 \iff (\gamma_2 - \gamma_1)(R_2 - R_1) \le 0 \iff R_2 \le R_1$$

Now use this in the original inequality: 

$$E_1 + \gamma_1 N_1 \le E_2 + \gamma_1 N_2 \iff E_1 - E_2 \le \gamma_1(R_2 - R_1) \le 0 \iff E_1 \le E_2$$

And we can conclude that increasing $\gamma$ can only ever decrease the L1 norm thus increasing the margin and 
similarly only ever increase the total slack. That is exactly what we would expect intuitively, increasing $\gamma$
increases the cost of the L1 norm term, raise that price and we buy more margin but accept more slack. 

An important sidenote to remember is that total slack is only an upper bound on the # of errors, increasing $\gamma$
could very well decrease the # of errors AND increase the margin, finding this perfect point however is impossible.

#### Appendix Section
Only here to prove/discuss why minimizing the L1 norm maximizes the margin measured in the max-norm. Since 
we can't really do much with this fact, I didn't deem it useful enough for the main section.

**Hölder's Inequality**
Let $p, q \in [1, \infty]$ with $\frac{1}{p} + \frac{1}{q} = 1$. Exponents related this way are called conjugate. Then

$$\sum_i |x_i y_i| \;\le\; \Big(\sum_i |x_i|^p\Big)^{1/p} \Big(\sum_i |y_i|^q\Big)^{1/q},$$

The RHS are the general forms for any possible norm, for example $p=1$ is the one-norm, $p=2$ is the Euclidean
and $p=\infty$ is the max-norm. With $p=2$ the inequality is just Cauchy-Schwarz.

**Our Problem**
Our case is an application of this using the pair of norms $(1, \infty)$. 

The max-norm distance from $x$ to $H$ is the smallest step $d$ measured by $||d||_{\infty} = \operatorname{max}_i|d_i|$ 
that lands on $H$. Before the step was the vector $z$ and we could use orthogonality. Here we want the vector 
(step) with the shortest distance measured in the max-norm. $x + d$ should land on the decision boundary so 
we have:

$$\operatorname{dist}(x, H) = \operatorname{min} ||d||_{\infty} \quad \text{s.t.} \quad w^T(x+d) + b = 0$$

The constraint gives $w^Td = -f(x)$ so the step has to change $f$ by exactly -f(x). Now if every 
coordinate may move at most $\varepsilon$ then we have $||d||_{\infty} = \varepsilon$ then:

$$
\begin{aligned}
|w^T d| &= \Big|\sum_i w_i d_i\Big| \\
&\le \sum_i |w_i|\,|d_i| && \text{(triangle inequality)} \\
&\le (\sum_i |w_i|^1\Big)^{1/1} (\sum_i |y_i|^q\Big)^{1/q}, \quad q \to \infty \\
&= ||w||_1 \cdot \operatorname{lim}_{g \to \infty} (\sum_i |y_i|^q\Big)^{1/q} \\
&= ||w||_1 \cdot ||d||_{\infty}
\end{aligned}
$$

So $|w^Td| \le ||d||_{\infty}$. Now the question is when do both $\le$ become qualities? The triangle inequality is tight 
when every term has the same sign, the second step is tight when every $|d_i| = \varepsilon$ 
(for every $i$ with $w_i \neq 0$. Both hold exactly when $d_i = \varepsilon \operatorname{sign}(w_i)$ 
then $w^Td = \varepsilon ||w||_1$.

Combining what we know:
- Any $d$ that reaches $H$ satisfies $|f(x)| = |w^Td| \le ||d||_{\infty} ||w||_1$ thus $||d||_{\infty} \ge |f(x)| / ||w||_1$.
- Take $d = -(f(x)||w||_1) \cdot \operatorname{sign}(w)$ then $w^Td = -(f(x) / ||w||_1) \sum w_i \operatorname{sign}(w_i) = -(f(x) / ||w||_1) \cdot ||w||_1 = -f(x)$ so $x+d$ lies on $H$ and $||d||_{\infty} = |f(x)| / ||w||_1$.
- Since this is on the lower bound of the constraint, we can conclude that $\operatorname{dist}(x, H) = |f(x)| / ||w||_1$. A point on the edge hyperplane has |f(x)| = 1 so the margin is $1/||w||_1$.

Why intuitively? Under a max-norm budget $\varepsilon$, moving one pixel (coordinate) by that amount costs the same as moving all the coordinates by that amount since the norm only concerns the max. So the cheapest way to reach H is to use every coordinate, each nudged by $\varepsilon$ in the direction that lowers $f$.

|                   | Euclidean distance                                        | Max-norm distance                                              |
|-------------------|-----------------------------------------------------------|----------------------------------------------------------------|
| **Inequality**    | Cauchy–Schwarz: $\lvert w^T d\rvert \le \lVert w\rVert_2 \lVert d\rVert_2$ | Hölder: $\lvert w^T d\rvert \le \lVert w\rVert_1 \lVert d\rVert_\infty$ |
| **Best step**     | $d$ parallel to $w$                                       | $d$ parallel to $\mathrm{sign}(w)$                             |
| **Distance to H** | $\lvert f(x)\rvert / \lVert w\rVert_2$                    | $\lvert f(x)\rvert / \lVert w\rVert_1$                         |