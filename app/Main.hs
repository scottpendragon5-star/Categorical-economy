module Main (main) where

import Examples.SignalingGame
import OpenGame.Dist           (Dist, uniform, prob, support, showDist)
import OpenGame.BayesianGame   (pureStrategy, bayesUpdate)
import qualified Data.Map.Strict as Map

-- ---------------------------------------------------------------------------
-- Prior (nature's move)
-- ---------------------------------------------------------------------------

prior :: Dist WorkerType
prior = uniform [minBound .. maxBound]

-- ---------------------------------------------------------------------------
-- Main
-- ---------------------------------------------------------------------------

main :: IO ()
main = do
  putStrLn $ rep '=' 64
  putStrLn "  Spence Education Signaling Game"
  putStrLn "  Bayesian Open Game -- Haskell Implementation"
  putStrLn $ rep '=' 64
  putStrLn "\n  Prior: nature (uniform [HighType, LowType])"
  putStrLn "\n  Payoffs:"
  putStrLn "    workerPayoff  t e w = wageValue w - educationCost t e"
  putStrLn "      educationCost HighType College = 1"
  putStrLn "      educationCost LowType  College = 3"
  putStrLn "      educationCost *        NoEd    = 0"
  putStrLn "      wageValue HighWage = 4,  wageValue LowWage = 1"
  putStrLn "    employerPayoff: (High,High)=2  (High,Low)=0  (Low,High)=-2  (Low,Low)=1"

  -- ---- Separating equilibrium -------------------------------------------
  -- Haskell DSL equivalent:
  --   separatingStrategy =
  --     Kleisli (\t -> certainly (if t == HighType then College else NoEd))
  --     ::- Kleisli (\e -> certainly (if e == College then HighWage else LowWage))
  --     ::- Nil
  let (sepWS, sepES) = separatingStrategy
  runCheck prior "Separating  (High->College, Low->NoEd)" sepWS sepES

  -- ---- Pooling: both NoEd -----------------------------------------------
  let (poolWS, poolES) = poolingStrategy
  runCheck prior "Pooling  (both->NoEd, employer always->LowWage)" poolWS poolES

  -- ---- Pooling: both College (should NOT be a PBE) ----------------------
  let colWS = pureStrategy (const College)
      colES = pureStrategy (const LowWage)
  runCheck prior "Pooling  (both->College)" colWS colES

  -- ---- Enumerate all pure-strategy PBEs ---------------------------------
  putStrLn $ "\n" ++ rep '=' 64
  putStrLn "  Enumerating all pure-strategy Perfect Bayesian Equilibria"
  putStrLn $ rep '=' 64
  let eqs = enumeratePurePBE prior
  putStrLn $ "\n  Found " ++ show (length eqs) ++ " PBE(s):\n"
  mapM_ (uncurry printEq) (zip [1 :: Int ..] eqs)

-- ---------------------------------------------------------------------------
-- Helpers
-- ---------------------------------------------------------------------------

runCheck :: Dist WorkerType -> String -> WorkerStrategy -> EmployerStrategy -> IO ()
runCheck p name ws es = do
  putStrLn $ "\n" ++ rep '-' 64
  putStrLn $ "  " ++ name
  putStrLn $ rep '-' 64

  putStrLn "  Worker strategy  (Kleisli: WorkerType -> Dist Education):"
  mapM_ (\t -> putStrLn $ "    " ++ padR 10 (show t) ++ " -> " ++ showDist (ws t))
        [minBound .. maxBound :: WorkerType]

  putStrLn "  Employer strategy  (Kleisli: Education -> Dist Wage):"
  mapM_ (\e -> putStrLn $ "    " ++ padR 10 (show e) ++ " -> " ++ showDist (es e))
        [minBound .. maxBound :: Education]

  let (wPayoffs, ePayoffs) = signalingGame p ws es
  putStrLn "\n  Expected payoffs:"
  mapM_ (\t -> putStrLn $ "    Worker(" ++ show t ++ "): "
               ++ show (Map.findWithDefault 0 t wPayoffs))
        [minBound .. maxBound :: WorkerType]
  mapM_ (\e -> putStrLn $ "    Employer(obs " ++ show e ++ "): "
               ++ show (Map.findWithDefault 0 e ePayoffs))
        [minBound .. maxBound :: Education]

  putStrLn "\n  Bayesian beliefs  mu(type | education):"
  mapM_ (\e -> do
    let mu     = bayesUpdate p ws e
        onPath = any (\t -> prob (ws t) e > 0) (support p)
        note   = if onPath then "" else "  <- off-path (prior used)"
    putStrLn $ "    mu(. | " ++ padR 8 (show e) ++ ") = " ++ showDist mu ++ note
    ) [minBound .. maxBound :: Education]

  let issues = checkPBE p ws es
  putStrLn ""
  if null issues
    then putStrLn "  [OK] Perfect Bayesian Equilibrium"
    else do
      putStrLn "  [NO] NOT a PBE:"
      mapM_ (\iss -> putStrLn $ "       " ++ iss) issues

printEq :: Int -> (WorkerStrategy, EmployerStrategy) -> IO ()
printEq i (ws, es) = do
  let hc = head [ e | e <- [minBound..], prob (ws HighType) e > 0 ] :: Education
      lc = head [ e | e <- [minBound..], prob (ws LowType)  e > 0 ] :: Education
      nw = head [ w | w <- [minBound..], prob (es NoEd)     w > 0 ] :: Wage
      cw = head [ w | w <- [minBound..], prob (es College)  w > 0 ] :: Wage
  putStrLn $ "  [" ++ show i ++ "]  Worker:   {HighType->" ++ show hc
          ++ ", LowType->" ++ show lc ++ "}"
  putStrLn $ "        Employer: {NoEd->" ++ show nw
          ++ ", College->" ++ show cw ++ "}\n"

rep :: Char -> Int -> String
rep c n = replicate n c

padR :: Int -> String -> String
padR n s = s ++ replicate (max 0 (n - length s)) ' '
