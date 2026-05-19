-- | Spence (1973) Education Signaling Game as a Bayesian Open Game.
--
-- Open game composition:
--
--   nature --> worker decision --> employer decision
--               (sees own type)   (sees education only)
--
-- The information structure is encoded in the Strategy types:
--   WorkerStrategy   :: WorkerType -> Dist Education   (input = private type)
--   EmployerStrategy :: Education  -> Dist Wage         (input = public signal)
module Examples.SignalingGame
  ( WorkerType (..)
  , Education (..)
  , Wage (..)
  , educationCost
  , wageValue
  , workerPayoff
  , employerPayoff
  , WorkerStrategy
  , EmployerStrategy
  , separatingStrategy
  , poolingStrategy
  , signalingGame
  , checkPBE
  , enumeratePurePBE
  ) where

import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map
import OpenGame.Dist
import OpenGame.BayesianGame

-- ---------------------------------------------------------------------------
-- 1. Domain types
-- ---------------------------------------------------------------------------

data WorkerType = HighType | LowType
  deriving (Eq, Ord, Show, Enum, Bounded)

data Education = NoEd | College
  deriving (Eq, Ord, Show, Enum, Bounded)

data Wage = LowWage | HighWage
  deriving (Eq, Ord, Show, Enum, Bounded)

-- ---------------------------------------------------------------------------
-- 2. Payoffs
-- ---------------------------------------------------------------------------

educationCost :: WorkerType -> Education -> Double
educationCost _        NoEd    = 0
educationCost HighType College = 1
educationCost LowType  College = 3

wageValue :: Wage -> Double
wageValue HighWage = 4
wageValue LowWage  = 1

workerPayoff :: WorkerType -> Education -> Wage -> Double
workerPayoff t e w = wageValue w - educationCost t e

employerPayoff :: WorkerType -> Wage -> Double
employerPayoff HighType HighWage =  2
employerPayoff HighType LowWage  =  0
employerPayoff LowType  HighWage = -2
employerPayoff LowType  LowWage  =  1

-- ---------------------------------------------------------------------------
-- 3. Strategy types  (Kleisli arrows)
-- ---------------------------------------------------------------------------

type WorkerStrategy   = Strategy WorkerType Education
type EmployerStrategy = Strategy Education  Wage

-- ---------------------------------------------------------------------------
-- 4. Named strategy profiles
-- ---------------------------------------------------------------------------

-- | Separating equilibrium — Haskell DSL equivalent:
--
-- > separatingStrategy =
-- >   Kleisli (\t -> certainly (if t == HighType then College else NoEd))
-- >   ::- Kleisli (\e -> certainly (if e == College then HighWage else LowWage))
-- >   ::- Nil
separatingStrategy :: (WorkerStrategy, EmployerStrategy)
separatingStrategy =
  ( pureStrategy $ \t -> if t == HighType then College else NoEd
  , pureStrategy $ \e -> if e == College  then HighWage else LowWage
  )

-- | Pooling equilibrium: both types choose NoEd; employer always offers LowWage.
poolingStrategy :: (WorkerStrategy, EmployerStrategy)
poolingStrategy =
  ( pureStrategy $ \_ -> NoEd
  , pureStrategy $ \_ -> LowWage
  )

-- ---------------------------------------------------------------------------
-- 5. The open game
-- ---------------------------------------------------------------------------

-- | Simulate the game and return expected payoffs.
--   Composition: nature -> worker (sees type) -> employer (sees education only)
signalingGame
  :: Dist WorkerType
  -> WorkerStrategy
  -> EmployerStrategy
  -> (Map WorkerType Double, Map Education Double)
signalingGame prior ws es =
  let workerEV = Map.fromList
        [ (t, expectedValue (ws t) $ \e ->
                expectedValue (es e) $ \w -> workerPayoff t e w)
        | t <- [minBound .. maxBound]
        ]
      employerEV = Map.fromList
        [ (e, sum
            [ prob prior t * prob (ws t) e * prob (es e) w * employerPayoff t w
            | t <- [minBound .. maxBound :: WorkerType]
            , w <- [minBound .. maxBound]
            ])
        | e <- [minBound .. maxBound]
        ]
  in  (workerEV, employerEV)

-- ---------------------------------------------------------------------------
-- 6. PBE verification
-- ---------------------------------------------------------------------------

-- | Check whether a strategy profile is a Perfect Bayesian Equilibrium.
--   Returns [] iff it is a PBE (no profitable deviations for any player).
checkPBE :: Dist WorkerType -> WorkerStrategy -> EmployerStrategy -> [String]
checkPBE prior ws es = wIssues ++ eIssues
  where
    tol   = 1e-9
    types = [minBound .. maxBound] :: [WorkerType]
    edus  = [minBound .. maxBound] :: [Education]
    wages = [minBound .. maxBound] :: [Wage]

    BRCheck _ wDevs = workerBR   types edus wages ws es workerPayoff   tol
    BRCheck _ eDevs = employerBR prior edus wages ws es employerPayoff tol

    fmt (desc, v, c) = desc ++ ": " ++ show v ++ " > " ++ show c
    wIssues = map fmt wDevs
    eIssues = map fmt eDevs

-- | Exhaustive search over all pure-strategy profiles.
enumeratePurePBE :: Dist WorkerType -> [(WorkerStrategy, EmployerStrategy)]
enumeratePurePBE prior =
  [ (ws, es)
  | hChoice  <- [minBound .. maxBound] :: [Education]
  , lChoice  <- [minBound .. maxBound] :: [Education]
  , let ws = pureStrategy $ \t -> if t == HighType then hChoice else lChoice
  , noedWage <- [minBound .. maxBound] :: [Wage]
  , colWage  <- [minBound .. maxBound] :: [Wage]
  , let es = pureStrategy $ \e -> if e == NoEd then noedWage else colWage
  , null (checkPBE prior ws es)
  ]
