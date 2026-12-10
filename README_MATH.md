# Projekt LINALG SF1672

Grupp: Linear Programming 2 
- Karl Alexander Oddshammar
- Victor Colton Oddshammar
- Jakob Bergström
- Carl Kjellberg
- Rasums Willén
- Axel Ahldin


## Implemenation Summary
We have constructed a linear classifier that classifies handwritten images (0 vs 1s) from the [MNIST](https://www.kaggle.com/datasets/hojjatk/mnist-dataset) dataset. 

We used two methods, the centroid method as a control method and one method that uses a linear-programming
approach. In short, the MNIST dataset contains(ed) 14,780 images of 0s, and 1s, with about the same number of both classes.
We divided it into 11,000 training images to train the models on and used 3,780 for validation. The split was made
using a random permutation of the array indices.

Each image in MNIST is 28x28 in grayscale, so only one value per pixel indicating the intensity of said pixel (0 = black),
(1 = white). We flattened each image into a (784, ) vector. We then relabeled the 0s to have label -1 and the ones to have
label 1. 

## Mathematical Background

### Phase 1 - The problem setup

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
i, or on other words how much we are violating constraint i. This is needed because the data will not be perfectly 
linearly separable (and we need something to minimize, see below).  

- **The $\gamma ||w||_1$ term**: This usage is called L1-Lasso and is commonly used for feature selection. 
$\gamma$ is a hyperparameter choosen on the validation set. $||w||_1$ is the L1 norm (search it up online). 
In short, penalizing a large L1-norm means that the margin measured in the $L_{\infty}$ norm is maximized. What the
margin is and the consequences are discussed more in detail below. The general result is that it penalizes
large weights, specifically penalizing the L1 norm causes a lot of weights to go to 0 resulting in a sparse
representation. I recommend consulting the presentation slide 13 for a solid visual. 

- **What to minimize?** We cannot directly minimize the no. of errors directly, there is no clean linear way
to do so, we could have an algo that checks solutions to find the best ones but then a) it would have nothing to do 
with LP which is what the assignment is about, b) that's generally speaking NP-hard and unfeasible anyways. Therefore,
we minimize the sum of the slack-variables (the $\xi$ terms). This is an upper-bound on the total number of errors: $\sum \xi_i = \text{max \# of errors}$.
**Why**: misclassfied means $y_i f(x_i) \le 0$ and we have $\xi_i \ge 1 - y_i f(x_i)$ so we can conclude:
misclassified $\implies \xi_i \ge 1$ at any feasibly solution. So # errors $\le$ # $\{i: \xi_i \ge 1 \} \le \sum \xi_i$.
The converse statement: "$\xi_i \ge 1 \implies$ misclassified" is false in general. 

#### The Margin, definition and math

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

$$\frac{\partial g}{\partial z_j} = \text{impact on $\xi$ terms} + 2\gamma w_i$$

**Note**, note assmuming we are using $||w||_2^2$ as the penalty term which is the common choice to get rid of the square. 
As we will later see changing a variable is likely to impact the $\xi$ terms thus that effect is 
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
when discussing L1, vs L2, in our case that picture is a bit messy because the problem does not simply live in $\mathbb{R}^{784}$.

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

### Phase 2 - The Feasible Solution set

#### From the LP to standard form
First a brief recap of where we stand:

- Objective: $\sum_i \xi_i + \gamma ||w||_1$
- 11,000 constraints, currently inequalities: $y_i(w^Tx_i + b) \ge 1 - \xi_i$ 
- 11,000 additional constraints, $\xi_i \ge 0$

This is a feasible LP, but the simplex algo doesn't accept any LP, it works with one fixed form:

$$\operatorname{min}c^Tz \quad \text{s.t.} Mz = 1, \quad < \ge 0$$

Where:

- $z = (w, b, \xi)$: The parameter vector
- $c = (\gamma, 0, 1): The cost vector (the coefficients of the parameters in the objective)$
- $M$: A matrix containing every **equation** (so our current inequalities won't cut it).

Our current setup has 3 ways in which it doesn't satisfy the standard form:

1. $||w||_1 = \sum |w_i|$ is not linear, $|\cdot|$ has a kink at 0
2. $(w, b)$ are free, they can be negative so they don't satisfy $z \ge 0$
3. The constraints are inequalities, not equations

We fix these problems as follows:

1. Split every $(w, b)$ into two parts: $w_i = w_i^{+} - w_i^{-}$ and $b = b^{+} - b^{-}$. And $w_i^{\pm}, b^{\pm} \ge 0$
Now $(w, b)$ can still be negative or positive. It also solves problem 3 at the same time, for any split we have 
$|w_i| \le w_i^{+} + w_i^{-}$ with equality when one of the two parts is 0. (Example: $7 = 7-0 = 10-3$, $|7| = 7 - 0$ but 
$|7| < 7 + 3$). 

    Thus, replplace the $\gamma ||w||_1$ term with the linear term $\gamma \sum_i = (w_i^{+} + w_i^{-})$. This now isn't the
    true penalty, rather it's as shown an upper bound on the true penalty. **BUT** at the optimum we have an exact equality,
    why? Suppose both are positive, lower them both by $\operatorname{min}(w_i^{+} - w_i^{-})$:

   - The difference $w_i$ and so everything else, is unchanged
   - The objective drops by $2\gamma m$

So at the optimum one of the two is always 0, otherwise we could lower both and reduce the objective in which case
it cannot be an optimum. 

3. Now problem 3. Move the $\xi$ term to the LHS: $y_i f(x_i) + \xi_i \ge 1$. The LHS exceeds 1 by some non-negative amount,
give that amount a name: $s_i = y_i f(x_i) + \xi_i - 1 \ge 0$, now we can express the inequality as an equation instead:
$y_i f(x_i) + \xi_i - s_i = 1, \quad s_i \ge 0$. This is no new restriction, the original inequality is true only when
the $s_i$ it defines is non-negative. 

    $\xi_i$ vs $s_i$ can be viewed as two sides of the same coin. The following statements are true:

|                       | Beyond margin                | On margin                | Inside margin          | On decision boundary    | Misclassified   |
|-----------------------|------------------------------|--------------------------|------------------------|-------------------------|-----------------|
| **Slack $s_i$**       | $s_i > 0$                    | $s_i = 0$                | $s_i = 0$              | $s_i = 0$               | $s_i = 0$       |
| **Violation $\xi_i$** | $\xi_i = 0$                  | $\xi_i = 0$              | $0 < \xi_i < 1$        | $\xi_i = 1$             | $\xi_i > 1$     |
| **$y_i f(x_i)$**      | $1 + s_i > 1$                | $1$                      | $1 - \xi_i \in (0, 1)$ | $0$                     | $1 - \xi_i < 0$ |
| **Classification**    | Correct, beyond margin plane | Correct, on margin plane | Correct, inside margin | Ambiguous, $f(x_i) = 0$ | Incorrect       |

So the $s_i$ term measures how far beyond the margin we are, the $\xi_i$ term measures how much inside/wrong we are. 
**IMPORTANT**: One will note that this obviously isn't true for every point of the solution set, take the middle case for example,
any $\xi_i = s_i = k$ works. Simplex however, as will soon be clear, only visits vertices (explained later).
The columns in $M$ for $\xi_i$ and $s_i$ are $e_i$ and $-e_i$ which are dependent, so at any vertex they cannot both
be nonzero (also explained later).

Finally we are ready to assemble $M, z, c$. Use the splits shown above: $y_i x_i^Tw^{+} - y_i x_i^Tw^{-} + y_i b^{+} - y_i b^{+} + \xi_i - s_i = 1$.
Now stack all N = 11,000 of those as rows. $M$ should contain the coefficient for every equation (one equation per row) just
as usual. $c$ should be the coefficient of each parameter in the objective with the same ordering as the parameter vector $z$
so that $c^Tz$ is the objective. We get:

| Block of $z$          | Size    | Coefficients in row $i$     | Column block of $M$ | Cost in $c$ |
|-----------------------|---------|-----------------------------|---------------------|-------------|
| **$w^+$**             | $784$   | $y_i x_i^T$                 | $YX$                | $\gamma$    |
| **$w^-$**             | $784$   | $-y_i x_i^T$                | $-YX$               | $\gamma$    |
| **$b^+$, $b^-$**      | $1 + 1$ | $y_i$, $-y_i$               | $y$, $-y$           | $0$         |
| **$\xi$**             | $N$     | $1$ in position $i$         | $I_N$               | $1$         |
| **$s$**               | $N$     | $-1$ in position $i$        | $-I_N$              | $0$         |

That gives $M^{11000 \times 23570}$.

#### Feasible Solution Geometry
The feasible set of solutions is $P = \{z \in \mathbb{R}^{23570} : Mz = 1, z \ge 0\}$. The P intersection in $\mathbb{R}^{23570}$
is essentially cut out in two stages. $\{Mz = 1\}$ is an affine subspace (since it doesn't contain 0 but can be made into
a subspace via a shift). M has rank 11,000 since it containts the identity block $I_N$ and has 11,000 rows (max 11K pivots).
That leaves 12,570 free variables hence the subpace has dimension 23,570 - 11,000 = 12,570.

Every $z_i \ge 0$ constraint cuts $\mathbb{R}^{23570}$ into a half-space and we make 23,570 of those cuts. The solution
set is a convex polyhedron, the below isn't really the same setup as ours but helps the intuition: 

![Polyhedron Solution Set](illustrations/polyhedron.svg)

Three important properties:
1. **Convex**: Don't worry too much about the proof. I have skipped it for brevity, the important bit is that its true. 
The consequence is that it is needed for a later proof regarding the optimum (why it sits at a vertex).

2. **Unbounded**: Raise $\xi_i$ and $s_i$ by the same amount, row i is unchanged because they cancel, raising the two 
$w$ or $b$ terms works the same way. 

3. **Has Vertices**: $P$ lies in $z \ge 0$ so it contains no full line, a line through any point eventually makes
some coordinate negative negative. A polyhedron without lines has at least one vertex (assuming it is non-empty).

4. **Non-Empty**: $w^+ = w^- = 0$, $b^+ = b^- = 0$, $\xi = 1$, $s = 0$ is a solution (this is where simplex later starts)
so the set is non empty.

**What is a vertex?** There are a few different ways to say that a $z \in P$ is a vertex:

1. Geometric: $z$ isn't the midpoint of two other points of P. (its a corner on the polyhedron)

2. Algebraic: the columns $a_j$ of M belonging to $z$'s nonzero entries are linearly independent.

3. Counting: enough "walls" $z_j$ = 0 are active to pin z down uniquely. Generically that's 12,570 zeros and N = 11,000 nonzeros, 
the basic variables. Think about the easy high school example with two equations in $\mathbb{R^2}$ and two additional constraints
like $x, y \ge 0$. In $\mathbb{R^2}$ if we are on two walls then we must be where two walls intersect (a corner).
The same is true in $\mathbb{R^12570}$.

This is very helpful indeed for us because it means the vertices will have the specific properties used earlier, specifically:
- $w_{i}^+$ and $w_{i}^-$ are never both nonzero
- $b^+$ and $b^-$ are never both nonzero
- $\xi_i$ and $s_i$ are never both nonzero

It follows because the column pairs ($y_i x_i, -y_i x_i$), ($y_i, -y_i$) and (e_i, -e_i) are each dependent. I recommend
consulting the table that described $M$ if this sounds confusing. The basic variables are nonzeros and the 
free variables are all set to 0. Since any of the pairs above cannot both be included in the basis (they cant both be pivot columns
since dependent) one is always set to 0.


#### Why the optimum exists, why it sits at a vertex, local and global optima
We have already stated above that $P$ is non-empty. We will not prove this formally here, instead an intuitive 
example will suffice. Consult slide 9 here. $c^Tz = k$ forms a hyperplane, the gradient of the objective is $c$ and
we want to minimize it so slide the plane in the direction $-c$ to improve the objective, the last contact this
$c^Tz = k$ plane can have with our polyhedron is either a flat face or a vertex. Either way there is A vertex that contains
the optima. 

Understanding the intuition above is enough, here is a more rigourous explanation: the sliding intuition gives us that the last
contact is on some face, not that it contains a corner. Counterexample, minimize $y$ over the half-plane $y \ge 0$, the last contact
is the entire x-axis so it contains no vertex. 

The proof idea is, *if we land on a flat face, walk along it until we hit its edge, then walk along the edge to get to a corner*. 
Let $z^*$ be optimal but not a vertex, then there is $\alpha \neq 0$ with $M\alpha = 0$ ($M(z^* + \alpha) = 1$) so $z^* \pm t \alpha$
is feasible for small t, the objective along that line is then $c^T(z^* \pm t\alpha = c^Tz \pm t c^T\alpha$. 

- If $c^T \alpha \neq 0$: one direction improves which is impossible so $c^T \alpha = 0$ and the line is flat.
- Move along it, in whichever of $\pm \alpha$ has a negative entry, until a coordinate hits 0. The point stays optimal and gains a zero.

Repeat this until the columns are independent. You end at an optimal vertex. **Important Caveat**:
On slide 9 you can picture P as full-dimensional, so stepping along −c is fine. In standard form it isn't, 
because P lies on the sheet {Mz = 1}, a 12,570-dimensional flat slice of \$mathbb{R}^{23570}$. Generically $−c$ points partly off the sheet, 
and stepping along it breaks Mz = 1. Two consequences:

- "Interior" means relative interior. P has no interior in R²³⁵⁷⁰ at all; it's a thin sheet.
- The direction you actually slide in is the part of $−c$ that lies along the sheet, which is its projection onto $\operatorname{null}(M)$.

The idea behind simplex is to move from one vertex to the next stopping when we are at this optima. How do we know 
when to stop? Imagine for ease of thought that $P$ is a cube in $\mathbb{R}^3$. We are sitting at a vertex/corner.  
Check every partial derivative of the objective with respect to changing one variable to move in the direction
along one edge of the cube to another vertex. Every point on the faces and inside the cube can be reached
via a linear combination of such moves. 

The derivatives are constant due to linearity. It follows that if all of those derivatives are negative then we
cannot move anywhere from our current position in the feasible region to another point and improve the objective, so
this local optima is also a global one. 

**Clarifying the basis** 

The *basis* refers to the specific set of independent columns 
when the matrix is reduced, as we have concluded there is always exactly 11,000 such these are vectors in $\mathbb{R}^11000$.
Thus this set of columns is a basis for $\mathbb{R^11000}$. Strictly speaking we have already "proved" some of these but 
the following properties follow:

- Imagine we have $m$ rows and $r \in \mathbb{R}^m$ and our system is: $Mz = r$, since we have columns in $M$ that form a 
basis for $\mathbb{R}^m$ and the system is consistent for all $r$. Spanning gives that a solution exists, independence gives 
uniqueness. 

- Let the change of basis matrix for the current basis be $P_{\beta}^{m \times m} = \begin{bmatrix} b_1 & b_2 & \cdots & b_m \end{bmatrix}$.
Since simplex sets all the free variables to 0, the solution of the basic variables is found via solving: $P_{\beta}z = r$. So the unique solution
is: $z = P_{\beta}^{-1} r$ since $P_{\beta}$ is invertible. $P_{\beta}^{-1}$ is the change of basis matrix for $\beta \longleftarrow \varepsilon$
so $P_{\beta}^{-1}r = [r]_{\beta}$, its the coordinate vector for $r$ in the basis $\beta$.

    Pivoting to a new basis is a set of row operations, each one can be achieved by left multiplication of an elementary matrix
    call the composition of these $E$. We have $[M | r] \sim E[M | r]$. Now simplex "pivots" until $P_{\beta}$ is the identity so
    $EP_{\beta} = I \iff E = P_{\beta}^{-1}$. Thus our reduced matrix is $E[M | r] = P_{\beta}^{-1}[M | r]$ so every column in the reduced matrix
    is the inverted change of basis matrix times the column before the pivot. 

- We can swap column $m_j$ in for the i-th basis vector and still have a basis exactly when the i-th coordinate of $m_j$ in
the current basis is nonzero. Why? Let $b_1, \ldots, b_m$ be a basis for $\mathbb{R}^m$ and write $m_j = c_1b_1 + \ldots + c_m b_m$.
Swap $b_i$ out for $m_j$, the new set is a basis if and only if $c_i \neq 0$. Mapping this onto later simplex, the basis is the current
basic columns, $m_j$ is the "entering column" $(c_1, \ldots, c_m)$ are the coordinates of $m_j$ in the current basis. As discussed above
this is exactly column $j$ which is $[m_j]_{\beta} = P_{\beta}^{-1} m_j$ in the reduced matrix where the basis is the identity.
$c_i$ is the entry in the "leaving variables" row (the row that solves for it).

    Why care? As we will later explain something called the "ratio test" will pick which i-th column to swap out from the basis and the mechanism 
    above guarantees that whatever we end up with after the swap is still a basis.

Another piece of for me confusing lingo. What I would call "pivoting", aka performing row operations
on the matrix to make column i which was previously a non-pivot column into a pivot column (and column j which was a pivot into a non pivot),
a lot of papers seem to be call just "pivot" or "pivots". Kinda confusing because the "pivots" are strictly speaking the elements 
themselves and not any process but that is the established lingo. 

**The Edge Directions**

This is how we move from one edge to the next. At a vertex with basis $\beta$, increase one nonbasic variable $z_j$ keeping the other
12,579 nonbasic ones at 0. That leaves exactly one degree of freedom which is what an "edge" is. This direction $\eta$ must satisfy
$M\eta = 0$ (otherwise $M(z + \eta) \neq 1$). This gives:

$$m_j + P_{\beta} \eta_{\beta} = 0 \implies \eta_{\beta} = -P_{\beta}^{-1}m_j$$

If the above was confusing, remember that all other non basic variables other than variable j are set to 0, so the current equation
is simply $[m_j, P_{\beta} | r]$. We write $\eta_{\beta}$ to indicate that only the elements in $\eta$ that will be scaling the $P_{\beta}$ matrix
are included. $\eta_j = 1$.  

We can conclude that our edge is $z + z_j\eta$, where $\eta = \text{(1 at j, $-P_{\beta}^{-1}m_i$ for the basis, 0 everywhere else)}$.
Call $z_j = t$ to indicate that it is the parameter we change to walk along our edge. Some basic variables shrink as $t$ grows. 
The first one to hit 0 stops us, we have hit another vertex and cannot walk anymore in this direction. This variable that hits
0 leaves the basis and $z_j$ enters it.

### Phase 3 - Simplex Implementation

#### The General Idea

We more or less already described it in phase 2. The whole idea is:
start at known solution $\rightarrow$ at vertex compute the partial derivatives (reduced costs) of changing each non-basic variable
$\rightarrow$ if all are 0, stop we are at the optima, otherwise take an improving edge, see how far we can move along it and swap one column $\rightarrow$ 

Phase 3 is all about how we represent all of this in one matrix. 

At vertex with basis $\beta$ we as discussed multiply $M$ by $P_{\beta}$ to get the solution for the current basis: $P_{\beta}^{-1} Mz = P_{\beta}^{-1} 1$.
In $P_{\beta}^{-1}M$ the colums become the identity so each row in $[P_{\beta}^{-1}M | P_{\beta}^{-1} 1]$ will read as:

$$z_B = P_{\beta}^{-1}1 - \sum_{\text{over nonbasic j}} [m]_{\beta} z_j$$

Notation warning! Here I use subscript B to indicate the sub vector that only contains the basic variables, it is NOT a coordinate vector.
There is nothing unusual here, this is just solving the basic variables in terms of the free variables, consequences:

- RHS: $z_B = P_{\beta}^{-1}1$ is the solution of the current basic variables (all nonbasic ones are set to 0). 
- Column j is $P_{\beta}^{-1} m_j$, from phase 2 we know that the edge direction for entering varible j is: $\eta_{j} = (1 \text{at} j, -P_{\beta}^{-1}m_j \text{for the basis}, 0 \text{otherwise})$. 

So the matrix stores this already, column j tells us how each solution of the basic variables changes when we change variable $z_j$. The whole idea is now to
pick a non-basic variable $z_j$ to increase (enter into the basis). There are different rules for determining which such variable
to pick, anyhow all the rules depend on the derivative. 

**The Objective Row**

We add a 11,001th row to our augmented matrix, referred to as the objective row. The row is the equation $c^Tz = 0$.
The rest of our matrix is already in desired form, now we want to perform row operations to get the objective row into
a specific form. The idea is, for every column that is a basic variable, use row operations, subtracting rows from above
to turn all those coefficients in $c$ to 0. Now all the information about the  derivative with respect to non-basic
variable $z_j$ will be baked into its coefficient, think of it as $g$ being the objective function then:

$$\frac{\partial g}{\partial z_j} = c_j$$

This isn't really true however, that derivative for moving $z$ in the direction $e_j$.But here we are holding the non-basic
variables zero and the constraints stay true so the current basic variables move with it and we are still on $\{Mz = 1 \}$,
so to be precise $c_j$ is the derivative of moving in the along the edge direction $\eta_j$.  

Since all the basic variables coefficients are now 1 (since $P_{\beta}^{-1} = I_N$) what we need to do for each column j that
is currently in the basis is to subtract to eliminate the coefficient that basic variable in the cost row: $R_{11001} = c_j R_i$
where i is the row that solves for that basic variable. Since the coefficient in $R_i$ is one the effect on $c_j$ is then $c_j - c_j \cdot 1 = 0$.

This effect of row operations can be achieved by substituting $z_B$ into $c^Tz$, then we have:

$$c_Tz = c_B^Tz_B = + \sum_{j \ \text{nonbasic}} c_j z_j =  c_B^T([1]_{\beta} - \sum_{j \  \text{nonbasic}} z_j [m_j]_{\beta} + \sum_{j \  \text{nonbasic}} c_j z_j = c_B^T[1]_{\beta} + \sum_{j \  \text{nonbasic}}(c_j - c_B^T[m_j]_{\beta}) z_j$$

Now we have the objective function expressed solely with the as a function of the non-basic variables:

$$g(z_N) = c_B^T[1]_{\beta} + \sum_{j \  \text{nonbasic}} \bar{d}_j z_j$$

And we have:

$$\frac{\partial g}{\partial z_j} = \bar{d}_j$$

**One Iteration**
1. Pick an entering $j$ with $\bar{d}_j \le 0$, see later on Dantzig vs steepest!

2. Ratio Test: Let $u = [m_j]_{\beta}$, Row i's basic variable is $([1]_{\beta})_i) - t u_i$ so only rows with $u_i \ge 0$ shrink. We need to deduce which basic variable in column j becomes 0 first, let $t^* = \operatorname{min} ([1]_{\beta})_i / u_i \quad \text{over} u_i \ge 0$. The leaving variable is the variable that is solved for by row i which has the smallest ratio $t^*$ (because that becomes 0 first). If no $u_i$ is positive the the LP is unbounded. That cannot happen for us since $c \ge 0$ so an improving column always has a positive entry.    

3. Pivot: Change basis $\beta \to \mathcal{C}$: the same basis but with one column swapped out. Then rinse and repeat. When no $\bar{d}_j \le 0$ then we are at the optima. 

**Important sidebenefit**: We can after every elimination of the cost row read what the current objective is directly from the RHS in row 11,001.
Why? It starts at 0. The starting point where the $\xi_i$ coefficients form an identity block is our starting vertex, so the objective here should be 11,000.
What happens when we eliminate the relevant elements in the cost row? The effect on the RHS for every row operation is -solution ($\xi_i = 1$) 11,000 times so the RHS becomes
-11,000. So far so good. 

After each pivot after, the effect is $-\bar{d}_j \times$ (new row r) and new row r has exactly RHS = $t^*$. By induction after each pivot 
the RHS is -current objective. So we can easily track the objective logging by -RHS each pivot. It should decrease by every pivot otherwise there is a bug.

#### Implementation Specifics and Common Issues

**Degeneracy**

Definition: Some basic variable = 0. Geometrically, more "walls" than necessary to pin down the point are active. For example,
imagine the high-school 2D example with 3 lines intersecting at the vertex where 2 lines would suffice. Then several bases describe the same point.
And we run the risk of cycling through these identical solutions over and over without improving. 

Our pivot rule has selected column j as the entering variable, the variable leaving will be the one which the ratio test determines becomes 0 first. 
Now recall: $z_B = [1]_{\beta} − \sum_{j \  \text{nonbasic}} z_j [m_j]_{\beta} = [1]_{\beta} - t \cdot u_i$. If a row has $([1]_{\beta})_r = 0$ and
$u_r >0$ then it cannot move at all and $t^* = 0$. The entering variable is still 0 and the leaving one is still 0 and the new basis
doesn't change the vertex or objective. 

A cheap remedy we used was adding a small random perbutation to the RHS. Why this solves it? Degeneracy occurs when some entry 
in the basis has solution 0, meaning its not actually a basis for dim N anymore but N - 1. Random noise added to the RHS almost certaintly 
breaks the linear dependency. 

**Pivot Rules: Dantzig vs Steepest**

We tried two main rules:
- Dantzig: Picks the variable with the most negative $\bar{d}_j$, this is problematic a) because $\bar{d}_j$ is measured in terms of per unit $z_j$, so choosing an arbitrary scaling (e.g. now measuring $z_j$ in kg instead of mg) completely changes the effect. b) it doesn't consider the step lenght, the derivative may be large but the allowed step is very small and the overall effect is small.

- Steepest Edge: Picks the biggest rate per unit of distance: $\bar{d}_j / ||\eta_j||_2$ this primarily solves the scaling problem with Dantzig. Empirically it also requires way fewer pivots compared to Dantzig. 

|                  | Dantzig                   | Steepest edge                                  | Greatest improvement                        |
|------------------|---------------------------|------------------------------------------------|---------------------------------------------|
| **Ranks by**     | $d_j$                     | $d_j / \lVert \eta_j \rVert$                   | $d_j \cdot \theta_j$                        |
| **Meaning**      | improvement per unit of $x_j$ | improvement per unit of distance travelled | total improvement from actually taking the step |

The naive idea, why not instead calculate the greatest improvement? Aka the smallest value of allowed step * derivative $\bar{d} \cdot t^*$. 
Borrowing from empirical results of others (Jeroslow 1973), it has been noted that greatest improvement often results in fewer pivots
compared to Dantzig but it also has at least as bad of a worst-case scenario. 


**The warm start (seed run**)

Since $\gamma$ is a hyperparam we want to tune on the validation set, we start at $\beta =$ the $\xi$ columns, so $P_{\beta} = I_N$, $P_{\beta}^{-1}M$ and $[1]_{\beta} = 1 \ge 0$. The starting vertex is feasible immediately, so no phase 1 is needed.

$\gamma$ only appears in $c$, the rest of the matrix doesn't change, so any solution for $\gamma_1$ is also valid for $\gamma_2$.
Hence why we used the strategy to first do a single run with a "seed" $\gamma$ training that to optimility. Then from there
we trained on all the different $\gamma$ we wanted to test on. This reduced the total number of pivots significantly,
the cold-run needed circa 13,600 pivots vs the warm runs requiring circa 700-4000 pivots. 

**Why is our solver so slow and suggested fixes?**

- Cold-run stats: objective 11,000 $\to$ 420.96 in 13,600 pivots total 874 sec that is 64 ms/per pivot. 
- Using float 64, every pivot needs a few GPU-CPU syncs for the pivot rule application
- presolve, easy win that we havent implemented yet
- Already using steepest edge and random perbutation to break cycling


### Appendix Section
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

So $|w^Td| \le ||d||_{\infty}$. Now the question is when do both $\le$ become equalities? The triangle inequality is tight 
when every term has the same sign, the second step is tight when every $|d_i| = \varepsilon$ 
(for every $i$ with $w_i \neq 0$. Both hold exactly when $d_i = \varepsilon \operatorname{sign}(w_i)$ 
then $w^Td = \varepsilon ||w||_1$.

Combining what we know:

- Any $d$ that reaches $H$ satisfies $|f(x)| = |w^Td| \le ||d||_{\infty} ||w||_1$ thus $||d||_{\infty} \ge |f(x)| / ||w||_1$.
- Take $d = -(f(x)||w||_1) \cdot \operatorname{sign}(w)$ then $w^Td = -(f(x) / ||w||_1) \sum w_i \operatorname{sign}(w_i) = -(f(x) / ||w||_1) \cdot ||w||_1 = -f(x)$ so $x+d$ lies on $H$ and $||d||_{\infty} = |f(x)| / ||w||_1$.
- Since this is on the lower bound of the constraint, we can conclude that $\operatorname{dist}(x, H) = |f(x)| / ||w||_1$. A point on the edge hyperplane has |f(x)| = 1 so the margin is $1/||w||_1$.

Why intuitively? Under a max-norm budget $\varepsilon$, moving one pixel (coordinate) by that amount costs the same as moving all the coordinates by that amount since the norm only concerns the max. So the cheapest way to reach H is to use every coordinate, each nudged by $\varepsilon$ in the direction that lowers $f$.

|                   | Euclidean distance                                   | Max-norm distance                                        |
|-------------------------|--------------------------------------------------|------------------------------------------------------|
| **Inequality**    | Cauchy–Schwarz                                       | Hölder                                                   |
| **Bound**         | $\lvert w^T d\rvert \le \lVert w\rVert_2 \lVert d\rVert_2$ | $\lvert w^T d\rvert \le \lVert w\rVert_1 \lVert d\rVert_\infty$ |
| **Best step**     | $d$ parallel to $w$                                  | $d$ parallel to $\mathrm{sign}(w)$                       |
| **Distance to H** | $\lvert f(x)\rvert / \lVert w\rVert_2$               | $\lvert f(x)\rvert / \lVert w\rVert_1$                   |

