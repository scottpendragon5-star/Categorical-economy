-- | Core machinery for Bayesian open games.
--
-- Information asymmetry is encoded in the *input type* of each player's
-- Kleisli arrow (Strategy):
--   private signal  -> full hidden state as input
--   public signal   -> only the observable projection as input
module OpenGame.BayesianGame
  ( Strategy
  , pureStrategy
  , bayesUpdate
  , BRCheck (..)
  , workerBR
  , employerBR
  ) where

import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import OpenGame.Dist

-- ---------------------------------------------------------------------------
-- Strategy  (Kleisli arrow)
-- ---------------------------------------------------------------------------

-- | A strategy is a Kleisli arrow: observation -> Dist action.
--   Pure strategies are the special case where the distribution is a Dirac delta.
type Strategy obs act = obs -> Dist act

-- | Lift a deterministic choice into a strategy.
--   Corresponds to  \obs -> certainly (f obs)  in the open-games DSL.
pureStrategy :: Ord act => (obs -> act) -> Strategy obs act
pureStrategy f obs = certainly (f obs)

-- ---------------------------------------------------------------------------
-- Bayesian belief update
-- ---------------------------------------------------------------------------

-- | μ(state | signal) via Bayes' rule.
--   Off-equilibrium-path (denominator = 0): return the prior.
bayesUpdate
  :: (Ord state, Ord signal)
  => Dist state              -- ^ Prior P(state)
  -> Strategy state signal   -- ^ σ(signal | state)
  -> signal                  -- ^ Observed signal
  -> Dist state              -- ^ Posterior μ(state | signal)
bayesUpdate prior sigma sig =
  let states  = support prior
      unnorm  = Map.fromList
                  [(t, prob prior t * prob (sigma t) sig) | t <- states]
      total   = sum (Map.elems unnorm)
  in  if total > 0
        then Dist (Map.map (/ total) unnorm)
        else prior

-- ---------------------------------------------------------------------------
-- Sequential-rationality checks
-- ---------------------------------------------------------------------------

data BRCheck = BRCheck
  { isOptimal  :: Bool
  , deviations :: [(String, Double, Double)]  -- (label, gain, current)
  }

-- | Check that the worker's strategy is a best response.
--   The worker observes their own type (full private information).
workerBR
  :: (Show t, Ord t, Show e, Ord e, Ord w)
  => [t]                        -- ^ All types
  -> [e]                        -- ^ All education choices
  -> [w]                        -- ^ All wages
  -> Strategy t e               -- ^ Worker's strategy
  -> Strategy e w               -- ^ Employer's strategy
  -> (t -> e -> w -> Double)    -- ^ Worker payoff
  -> Double                     -- ^ Tolerance
  -> BRCheck
workerBR types edus wages ws es payoff tol =
  let devs = do
        t <- types
        let cur  = expectedValue (ws t) $ \e ->
                     expectedValue (es e) $ \w -> payoff t e w
        eDev <- edus
        let vDev = expectedValue (es eDev) $ \w -> payoff t eDev w
        if vDev > cur + tol
          then return ("Worker(" ++ show t ++ ")->" ++ show eDev, vDev, cur)
          else []
  in  BRCheck (null devs) devs

-- | Check that the employer's strategy is a best response given Bayesian beliefs.
--   The employer observes the education signal but NOT the worker's type.
employerBR
  :: (Show e, Ord e, Show w, Ord w, Ord t)
  => Dist t                     -- ^ Prior over types
  -> [e]                        -- ^ All education signals
  -> [w]                        -- ^ All wages
  -> Strategy t e               -- ^ Worker's strategy (for belief update)
  -> Strategy e w               -- ^ Employer's strategy
  -> (t -> w -> Double)         -- ^ Employer payoff
  -> Double                     -- ^ Tolerance
  -> BRCheck
employerBR prior edus wages ws es payoff tol =
  let devs = do
        e <- edus
        let mu   = bayesUpdate prior ws e
            cur  = expectedValue mu $ \t ->
                     expectedValue (es e) $ \w -> payoff t w
        wDev <- wages
        let vDev = expectedValue mu $ \t -> payoff t wDev
        if vDev > cur + tol
          then return ("Employer(edu=" ++ show e ++ ")->" ++ show wDev, vDev, cur)
          else []
  in  BRCheck (null devs) devs
