-- | Probability monad: Dist a
--   Corresponds to the distribution type in the Haskell open-games DSL.
module OpenGame.Dist
  ( Dist (..)       -- expose constructor so BayesianGame can build raw Maps
  , certainly
  , uniform
  , bindDist
  , prob
  , support
  , expectedValue
  , showDist
  ) where

import Data.Map.Strict (Map)
import qualified Data.Map.Strict as Map

-- | Discrete probability distribution (the probability monad).
newtype Dist a = Dist { unDist :: Map a Double }

-- | Dirac delta: `certainly x` returns x with probability 1.
--   (= `certainly` in the Haskell open-games DSL)
certainly :: Ord a => a -> Dist a
certainly x = Dist (Map.singleton x 1.0)

-- | Uniform distribution over a non-empty list of values.
uniform :: Ord a => [a] -> Dist a
uniform [] = error "uniform: empty list"
uniform xs = let n = fromIntegral (length xs)
             in  Dist (Map.fromList [(x, 1.0 / n) | x <- xs])

-- | Monadic bind (>>=).
bindDist :: (Ord a, Ord b) => Dist a -> (a -> Dist b) -> Dist b
bindDist (Dist pa) f = Dist $
  Map.foldlWithKey' (\acc x px ->
    let Dist pb = f x
    in  Map.unionWith (+) acc (Map.map (* px) pb)
  ) Map.empty pa

-- | P(x) under this distribution.
prob :: Ord a => Dist a -> a -> Double
prob (Dist p) x = Map.findWithDefault 0.0 x p

-- | Elements with positive probability.
support :: Dist a -> [a]
support (Dist p) = Map.keys p

-- | E_x[f(x)].
expectedValue :: Dist a -> (a -> Double) -> Double
expectedValue (Dist p) f = sum [px * f x | (x, px) <- Map.toList p]

-- | Human-readable rendering.
showDist :: Show a => Dist a -> String
showDist (Dist p) =
  case Map.toList p of
    []  -> "{}"
    kvs -> "{" ++ foldr1 (\a b -> a ++ ", " ++ b)
                     [show k ++ ": " ++ fmt v | (k, v) <- kvs] ++ "}"
  where
    fmt v = show (fromIntegral (round (v * 1000) :: Int) / 1000.0 :: Double)
